"""Pasul 1 (doar CPU): descarcă textul românesc, îl curăță, antrenează vocabularul și îl transformă în numere.

Rezultat în --out: tokenizer.json, train.bin, val.bin (uint16), chat.npz, data_info.json
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import random
import shutil
import time

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from rogpt.text import clean_web, clean_wiki, normalize

SPECIAL = ["<|endoftext|>", "<|user|>", "<|assistant|>"]
EOT, USER, ASSISTANT = 0, 1, 2
WIKI_REPEAT = 3
CHAT_SETS = ["ro_sft_norobots", "ro_sft_dolly", "ro_sft_oasst", "ro_sft_alpaca_gpt4", "ro_sft_alpaca", "ro_sft_selfinstruct_gpt4"]

_tok = None


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def fetch(repo, filename, cache):
    for attempt in range(8):
        try:
            return hf_hub_download(repo, filename, repo_type="dataset", local_dir=cache)
        except Exception as e:
            log(f"descărcare eșuată ({attempt + 1}/8): {e}")
            time.sleep(30 * (attempt + 1))
    raise RuntimeError(f"nu pot descărca {repo}/{filename}")


def list_files(repo, folder, suffix=".parquet"):
    items = HfApi().list_repo_tree(repo, repo_type="dataset", path_in_repo=folder)
    return sorted(i.path for i in items if i.path.endswith(suffix))


def read_group(job):
    """Citește un grup de rânduri și întoarce textele curățate."""
    path, group, kind = job
    cols = ["text", "language_score"] if kind == "web" else ["text"]
    table = pq.ParquetFile(path).read_row_group(group, columns=cols).to_pydict()
    texts = []
    for i, raw in enumerate(table["text"]):
        if not raw:
            continue
        if kind == "web":
            if table["language_score"][i] < 0.9:
                continue
            t = clean_web(raw)
        else:
            t = clean_wiki(raw)
        if t:
            texts.append(t)
    return texts


def init_worker(tok_path):
    global _tok
    _tok = Tokenizer.from_file(tok_path)


def tokenize_group(job):
    texts = read_group(job)
    if not texts:
        return [], np.zeros(0, np.uint16), []
    hashes = [hashlib.blake2b(t[:600].encode(), digest_size=8).digest() for t in texts]
    encs = _tok.encode_batch(texts, add_special_tokens=False)
    lens = [len(e.ids) + 1 for e in encs]
    flat = np.empty(sum(lens), np.uint16)
    pos = 0
    for e, n in zip(encs, lens):
        flat[pos:pos + n - 1] = e.ids
        flat[pos + n - 1] = EOT
        pos += n
    return hashes, flat, lens


def jobs_for(path, kind, limit=None):
    n = pq.ParquetFile(path).num_row_groups
    return [(path, g, kind) for g in range(n if limit is None else min(n, limit))]


def train_tokenizer(texts, vocab_size, out_path):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        min_frequency=2,
        show_progress=False,
    )
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    tok.train_from_iterator(texts, trainer=trainer, length=len(texts))
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    assert [tok.token_to_id(s) for s in SPECIAL] == [EOT, USER, ASSISTANT]
    tok.save(out_path)
    return tok


# ---------- conversații ----------

IDENTITY = [
    (["Cine ești?", "Cine ești tu?", "Spune-mi cine ești.", "Ce ești tu?"],
     "Sunt RoGPT, un model mic de limbă română, antrenat de la zero. Rulez direct în browserul tău."),
    (["Cum te cheamă?", "Care e numele tău?", "Ai un nume?"], "Mă cheamă RoGPT."),
    (["Cine te-a creat?", "Cine te-a făcut?", "Cine te-a antrenat?"],
     "M-a antrenat Andrei, un elev din București, folosind doar texte în limba română."),
    (["Salut!", "Salut", "Bună!", "Bună ziua!", "Hei", "Ceau"], "Salut! Cu ce te pot ajuta?"),
    (["Ce faci?", "Ce mai faci?", "Cum ești?"], "Bine, mulțumesc! Sunt gata să discutăm. Tu ce mai faci?"),
    (["Mulțumesc!", "Mersi", "Mulțumesc mult"], "Cu mare drag! Dacă mai ai întrebări, sunt aici."),
    (["La revedere!", "Pa", "Pe curând"], "La revedere! O zi frumoasă!"),
    (["Vorbești engleză?", "Do you speak English?"], "Eu am învățat doar limba română, așa că te rog să-mi scrii în română."),
]


def chat_examples(cache):
    for name in CHAT_SETS:
        path = fetch(f"OpenLLM-Ro/{name}", f"{name}.json", cache)
        with open(path, encoding="utf-8") as f:
            rows = json.load(f)
        kept = 0
        for row in rows:
            msgs = to_turns(row)
            if not msgs:
                continue
            if any("```" in content or len(content) > 1800 for _, content in msgs):
                continue
            kept += 1
            yield [(role, normalize(content).strip()) for role, content in msgs]
        log(f"{name}: {kept} conversații păstrate din {len(rows)}")
        assert kept, f"{name}: format necunoscut, n-am putut citi nimic"


def to_turns(row):
    """Aduce toate formatele (messages / instruction+output) la o listă de (rol, text)."""
    if "messages" in row:
        if any(m.get("role") == "system" for m in row["messages"]):
            return None
        turns = [("user" if m["role"] in ("user", "prompter") else "assistant", m["content"]) for m in row["messages"] if m.get("content")]
    else:
        question = (row.get("instruction") or "").strip()
        extra = (row.get("input") or row.get("context") or "").strip()
        answer = (row.get("output") or row.get("response") or "").strip()
        if not question or not answer:
            return None
        turns = [("user", question + ("\n" + extra if extra else "")), ("assistant", answer)]
    if len(turns) < 2 or turns[0][0] != "user":
        return None
    return turns


def encode_chat(tok, msgs, max_len):
    ids, mask = [], []
    for role, content in msgs:
        head = USER if role == "user" else ASSISTANT
        body = tok.encode(content, add_special_tokens=False).ids
        # modelul învață răspunsurile și când să se oprească (începutul întrebării următoare)
        stop_here = 1 if role == "user" and ids else 0
        ids += [head] + body
        mask += [stop_here] + [1 if role == "assistant" else 0] * len(body)
    ids.append(EOT)
    mask.append(1)
    if len(ids) > max_len or not any(mask):
        return None
    return ids, mask


def build_chat(tok, cache, out, max_len=768):
    ids_all, mask_all, lens = [], [], []
    rng = random.Random(7)

    def add(msgs):
        enc = encode_chat(tok, msgs, max_len)
        if enc:
            ids_all.extend(enc[0])
            mask_all.extend(enc[1])
            lens.append(len(enc[0]))

    for msgs in chat_examples(cache):
        add(msgs)
    for questions, answer in IDENTITY:
        for _ in range(150):
            add([("user", rng.choice(questions)), ("assistant", answer)])
    np.savez(os.path.join(out, "chat.npz"), ids=np.array(ids_all, np.uint16), mask=np.array(mask_all, np.uint8), lens=np.array(lens, np.int32))
    log(f"conversații: {len(lens)} exemple, {len(ids_all) / 1e6:.1f} M tokeni")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/kaggle/working/data")
    ap.add_argument("--cache", default="/tmp/rogpt_raw")
    ap.add_argument("--vocab", type=int, default=32000)
    ap.add_argument("--target-tokens", type=float, default=3.2e9)
    ap.add_argument("--web-files", type=int, default=3, help="câte fișiere FineWeb2 cel mult")
    ap.add_argument("--tok-web-groups", type=int, default=200)
    ap.add_argument("--val-tokens", type=float, default=2e6)
    ap.add_argument("--smoke", action="store_true", help="test rapid pe puține date")
    args = ap.parse_args()
    if args.smoke:
        args.target_tokens, args.web_files, args.tok_web_groups, args.val_tokens, args.vocab = 3e6, 1, 8, 2e5, 4000
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.cache, exist_ok=True)
    workers = max(1, os.cpu_count() or 1)

    log("descarc Wikipedia și Wikisource în română")
    wiki_files = list_files("omarkamali/wikipedia-monthly", "20250702.ro")
    if args.smoke:
        wiki_files = wiki_files[-1:]
    wiki_paths = [fetch("omarkamali/wikipedia-monthly", f, args.cache) for f in wiki_files]
    src_paths = [fetch("wikimedia/wikisource", f, args.cache) for f in list_files("wikimedia/wikisource", "20231201.ro")]
    web_files = list_files("HuggingFaceFW/fineweb-2", "data/ron_Latn/train")[: args.web_files]
    log("descarc primul fișier de text web")
    web_first = fetch("HuggingFaceFW/fineweb-2", web_files[0], args.cache)

    log("antrenez vocabularul")
    sample_jobs = jobs_for(web_first, "web", args.tok_web_groups)
    for p in wiki_paths:
        sample_jobs += jobs_for(p, "wiki", 4 if args.smoke else 60)
    with mp.get_context("spawn").Pool(workers) as pool:
        texts = [t for group in pool.imap_unordered(read_group, sample_jobs) for t in group]
    random.Random(1).shuffle(texts)
    total_chars = 0
    for i, t in enumerate(texts):
        total_chars += len(t)
        if total_chars > 900e6:
            texts = texts[:i]
            break
    log(f"eșantion: {len(texts)} documente, {min(total_chars, 900e6) / 1e6:.0f} M caractere")
    tok_path = os.path.join(args.out, "tokenizer.json")
    tok = train_tokenizer(texts, args.vocab, tok_path)
    del texts
    log(f"vocabular: {tok.get_vocab_size()} tokeni")

    build_chat(tok, args.cache, args.out)

    seen = set()
    stats = {"wiki": 0, "wikisource": 0, "web": 0, "docs": 0, "duplicates": 0}
    val_target, train_target = int(args.val_tokens), int(args.target_tokens)
    val_written = train_written = 0
    val_f = open(os.path.join(args.out, "val.bin"), "wb")
    train_f = open(os.path.join(args.out, "train.bin"), "wb")

    def consume(pool, jobs, source, repeat=1):
        nonlocal val_written, train_written
        for n, (hashes, flat, lens) in enumerate(pool.imap(tokenize_group, jobs, chunksize=1)):
            keep, pos = [], 0
            for h, length in zip(hashes, lens):
                if h in seen:
                    stats["duplicates"] += 1
                else:
                    seen.add(h)
                    keep.append(flat[pos:pos + length])
                    stats["docs"] += 1
                pos += length
            if not keep:
                continue
            arr = np.concatenate(keep)
            if source == "web" and val_written < val_target:
                val_f.write(arr.tobytes())
                val_written += len(arr)
                continue
            for _ in range(repeat):
                train_f.write(arr.tobytes())
                train_written += len(arr)
                stats[source] += len(arr)
            if n % 200 == 0:
                log(f"{source}: grup {n}/{len(jobs)}, total {train_written / 1e9:.2f} mld. tokeni")
            if train_written >= train_target:
                return True
        return False

    ctx = mp.get_context("spawn")
    with ctx.Pool(workers, initializer=init_worker, initargs=(tok_path,)) as pool:
        consume(pool, [j for p in wiki_paths for j in jobs_for(p, "wiki")], "wiki", repeat=WIKI_REPEAT)
        consume(pool, [j for p in src_paths for j in jobs_for(p, "wiki")], "wikisource")
        for p in wiki_paths + src_paths:
            os.remove(p)
        for i, name in enumerate(web_files):
            path = web_first if i == 0 else fetch("HuggingFaceFW/fineweb-2", name, args.cache)
            done = consume(pool, jobs_for(path, "web", 40 if args.smoke else None), "web")
            os.remove(path)
            if done:
                break

    val_f.close()
    train_f.close()
    info = {"vocab_size": tok.get_vocab_size(), "train_tokens": train_written, "val_tokens": val_written, **stats}
    with open(os.path.join(args.out, "data_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    shutil.rmtree(args.cache, ignore_errors=True)
    log("GATA", json.dumps(info))


if __name__ == "__main__":
    main()
