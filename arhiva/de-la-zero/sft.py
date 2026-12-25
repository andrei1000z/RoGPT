"""Pasul 3 (GPU): învață modelul să răspundă în conversație, pornind de la checkpoint-ul de bază."""
import argparse
import math
import os
import random
import time

import numpy as np
import torch
from tokenizers import Tokenizer

from rogpt.common import Ctx, TokenStream, find_files, save_atomic
from rogpt.model import Config, RoGPT, generate

EOT, USER, ASSISTANT = 0, 1, 2
QUESTIONS = ["Salut! Cine ești?", "Care este capitala României?", "Ce este fotosinteza?", "Dă-mi o idee de cadou pentru mama.",
             "Cum fac o omletă?", "Scrie o propoziție despre iarnă."]


def make_batches(examples, max_tokens, seed):
    """Grupează conversații de lungimi apropiate, ca să se piardă puțin pe umplutură."""
    order = sorted(range(len(examples)), key=lambda i: len(examples[i][0]))
    batches, current = [], []
    for i in order:
        longest = len(examples[i][0])
        if current and (len(current) + 1) * longest > max_tokens:
            batches.append(current)
            current = []
        current.append(i)
    if current:
        batches.append(current)
    random.Random(seed).shuffle(batches)
    return batches


def collate(examples, idx, device):
    longest = max(len(examples[i][0]) for i in idx)
    ids = np.full((len(idx), longest), EOT, np.int64)
    mask = np.zeros((len(idx), longest), np.float32)
    for row, i in enumerate(idx):
        e_ids, e_mask = examples[i]
        ids[row, :len(e_ids)] = e_ids
        mask[row, :len(e_mask)] = e_mask
    ids, mask = torch.from_numpy(ids).to(device), torch.from_numpy(mask).to(device)
    return ids[:, :-1], ids[:, 1:], mask[:, 1:]


def chat_reply(model, tok, question, use_amp, device):
    prompt = [USER] + tok.encode(question, add_special_tokens=False).ids + [ASSISTANT]
    with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
        out = generate(model, prompt, max_new=120, temperature=0.6, top_k=30, stop=(EOT, USER))
    return tok.decode(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="")
    ap.add_argument("--resume-dir", default="/kaggle/input")
    ap.add_argument("--out", default="/kaggle/working")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--max-hours", type=float, default=2.0)
    ap.add_argument("--batch-tokens", type=int, default=16384, help="tokeni pe placă la un pas mic")
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    args = ap.parse_args()
    started = time.time()
    ctx = Ctx()
    torch.manual_seed(7)
    os.makedirs(args.out, exist_ok=True)

    data_dirs = [args.data] if args.data else ["/kaggle/input"]
    chat_path = sorted(find_files("chat.npz", data_dirs))[0]
    data_dir = os.path.dirname(chat_path)
    tok = Tokenizer.from_file(os.path.join(data_dir, "tokenizer.json"))

    best = None
    for path in find_files("ckpt.pt", [args.out, args.resume_dir]):
        c = torch.load(path, map_location="cpu", weights_only=False)
        if best is None or c["train_seconds"] > best["train_seconds"]:
            best = {k: c[k] for k in ("model", "config", "train_seconds", "tokens", "step")}
    assert best, "nu există checkpoint de bază"
    config = Config(**best["config"])
    model = RoGPT(config).to(ctx.device)
    model.load_state_dict(best["model"])
    ctx.log(f"pornesc de la pasul {best['step']} ({best['tokens'] / 1e9:.2f} mld. tokeni)")

    z = np.load(chat_path)
    ids, mask, lens = z["ids"], z["mask"], z["lens"]
    ends = np.cumsum(lens)
    examples = [(ids[e - n:e], mask[e - n:e]) for e, n in zip(ends, lens) if n <= config.max_len]
    batches = make_batches(examples, args.batch_tokens, seed=3)
    per_rank = len(batches) // ctx.world
    total_micro = int(per_rank * args.epochs)
    total_steps = max(1, total_micro // args.accum)
    ctx.log(f"{len(examples)} conversații, {total_steps} pași")

    use_amp = ctx.device.type == "cuda"
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.05, fused=use_amp)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    params = list(model.parameters())
    plain = TokenStream(os.path.join(data_dir, "train.bin"), max(1, args.batch_tokens // 1024), min(1024, config.max_len), ctx, seed=99)

    def batch_stream():
        epoch = 0
        while True:
            order = list(range(len(batches)))
            random.Random(epoch).shuffle(order)
            for k in order[ctx.rank:per_rank * ctx.world:ctx.world]:
                yield batches[k]
            epoch += 1

    chats = batch_stream()
    micro, loss_sum, count = 0, 0.0, 0
    for step in range(total_steps):
        stop = ctx.broadcast([float(time.time() - started > args.max_hours * 3600)])[0]
        if stop:
            break
        lr = args.lr * min(1.0, (step + 1) / 100) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / total_steps)))
        for group in opt.param_groups:
            group["lr"] = lr
        for _ in range(args.accum):
            micro += 1
            if micro % 7 == 0:  # puțin text obișnuit, ca să nu uite limba
                x, y = next(plain)
                m = None
            else:
                x, y, m = collate(examples, next(chats), ctx.device)
            with torch.autocast(ctx.device.type, dtype=torch.float16, enabled=use_amp):
                loss = model(x, y, m)
            scaler.scale(loss / args.accum).backward()
            if m is not None:
                loss_sum += loss.item()
                count += 1
        ctx.sync_grads(params)
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        if (step + 1) % 100 == 0 or step == 0:
            ctx.log(f"conversație: pas {step + 1}/{total_steps} | pierdere {loss_sum / max(count, 1):.4f}")
            loss_sum, count = 0.0, 0
        if ctx.main and (step + 1) % 1000 == 0:
            ctx.log("   ▸", QUESTIONS[1], "→", chat_reply(model, tok, QUESTIONS[1], use_amp, ctx.device))

    if ctx.main:
        save_atomic({"model": model.state_dict(), "config": config.to_dict(), "base_tokens": best["tokens"]}, os.path.join(args.out, "model.pt"))
        for q in QUESTIONS:
            ctx.log("Întrebare:", q)
            ctx.log("   RoGPT:", chat_reply(model, tok, q, use_amp, ctx.device))
    ctx.close()


if __name__ == "__main__":
    main()
