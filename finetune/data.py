"""Datele pentru RoGPT „serios”: conversații în română pentru fine-tuning."""
import json
import random

# (set de pe Hugging Face, câte exemple luăm cel mult)
SETS = [
    ("ro_sft_norobots", None),
    ("ro_sft_oasst", None),
    ("ro_sft_dolly", None),
    ("ro_sft_selfinstruct_gpt4", 10000),
    ("ro_sft_alpaca_gpt4", 10000),
    ("ro_sft_magpie_reasoning", 40000),  # matematică și raționament pas cu pas
    ("ro_sft_ultrachat", 30000),         # conversații lungi, variate
    ("ro_sft_magpie_mt", 15000),
    ("ro_sft_orca", 15000),              # explicații detaliate
]
MAX_CHARS = 6000

IDENTITY = [
    (["Cine ești?", "Cine ești tu?", "Spune-mi cine ești.", "Ce ești tu?"],
     "Sunt RoGPT, un asistent care vorbește românește. Sunt construit pe modelul deschis Gemma 4 de la Google și adaptat pentru română de Andrei, un elev din București."),
    (["Cum te cheamă?", "Care e numele tău?"], "Mă cheamă RoGPT."),
    (["Cine te-a creat?", "Cine te-a făcut?", "Cine te-a antrenat?"],
     "Modelul de bază, Gemma 4, e făcut de Google. Andrei l-a adaptat pentru română și l-a numit RoGPT."),
    (["Ești făcut de la zero?", "Te-a construit Andrei de la zero?"],
     "Nu. Pornesc de la Gemma 4, un model deschis de la Google, pe care Andrei l-a antrenat în plus cu texte în română."),
]


def to_turns(row):
    """Orice format din seturile OpenLLM-Ro -> listă de mesaje user/assistant, sau None."""
    msgs = row.get("messages") or row.get("conversations")
    system = ""
    if not msgs and isinstance(row.get("data"), list):  # ultrachat: replici alternate
        msgs = [{"role": "user" if i % 2 == 0 else "assistant", "content": t} for i, t in enumerate(row["data"])]
    if msgs:
        out = []
        for m in msgs:
            role = m.get("role") or m.get("from")
            text = (m.get("content") or m.get("value") or "").strip()
            if role == "system":
                system = text
            elif text:
                out.append({"role": "user" if role in ("user", "prompter", "human") else "assistant", "content": text})
    else:
        system = (row.get("system") or "").strip()
        question = (row.get("instruction") or row.get("question") or "").strip()
        extra = (row.get("input") or row.get("context") or "").strip()
        answer = (row.get("output") or row.get("response") or "").strip()
        if not question or not answer:
            return None
        out = [{"role": "user", "content": question + ("\n\n" + extra if extra else "")},
               {"role": "assistant", "content": answer}]
    if out and out[-1]["role"] == "user":
        out.pop()
    if len(out) < 2 or out[0]["role"] != "user":
        return None
    if any(a["role"] == b["role"] for a, b in zip(out, out[1:])):
        return None
    if system:
        out[0] = {"role": "user", "content": system + "\n\n" + out[0]["content"]}
    if sum(len(m["content"]) for m in out) > MAX_CHARS:
        return None
    return out


def rows_of(repo):
    """Toate rândurile unui set, citite direct din fișierele lui."""
    from huggingface_hub import HfApi, hf_hub_download

    files = [f for f in HfApi().list_repo_files(repo, repo_type="dataset")
             if f.endswith((".json", ".jsonl", ".parquet")) and "info" not in f and "config" not in f]
    for name in sorted(files):
        path = hf_hub_download(repo, name, repo_type="dataset")
        if name.endswith(".parquet"):
            import pyarrow.parquet as pq
            yield from pq.read_table(path).to_pylist()
            continue
        with open(path, encoding="utf-8") as f:
            array = f.read(1) == "["
            f.seek(0)
            yield from json.load(f) if array else (json.loads(line) for line in f if line.strip())


def conversations(smoke=False, seed=7, holdout=None):
    rng = random.Random(seed)
    result = []
    for name, cap in SETS:
        good, seen = [], 0
        for row in rows_of(f"OpenLLM-Ro/{name}"):
            seen += 1
            turns = to_turns(row) if isinstance(row, dict) else None
            if turns:
                good.append(turns)
            if smoke and len(good) >= 100:
                break
        rng.shuffle(good)
        if cap:
            if holdout is not None:  # rânduri care nu intră în antrenare, pentru val loss
                holdout += good[cap:cap + 100]
            good = good[:cap]
        print(f"{name}: {len(good)} conversații din {seen}", flush=True)
        if not good:
            print(f"ATENȚIE: {name} are un format necunoscut, îl sar", flush=True)
        result += good
    assert len(result) > (300 if smoke else 50000), "prea puține date"
    for questions, answer in IDENTITY:
        for _ in range(2 if smoke else 40):
            result.append([{"role": "user", "content": rng.choice(questions)},
                           {"role": "assistant", "content": answer}])
    rng.shuffle(result)
    return result
