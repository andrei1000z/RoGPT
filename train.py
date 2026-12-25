"""Pasul 2 (GPU): antrenarea de bază. Se poate opri și relua oricând din checkpoint.

torchrun --nproc_per_node=2 train.py --total-hours 22 --max-hours 11
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
from tokenizers import Tokenizer

from rogpt.common import Ctx, TokenStream, find_files, save_atomic
from rogpt.model import Config, RoGPT, generate
from rogpt.muon import Muon

PROMPTS = ["România este o țară", "Într-o zi frumoasă de vară,", "Capitala Franței este", "Pentru a găti o ciorbă bună, mai întâi"]


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="", help="folderul cu train.bin (implicit: caută în /kaggle/input)")
    ap.add_argument("--resume-dir", default="/kaggle/input")
    ap.add_argument("--out", default="/kaggle/working")
    ap.add_argument("--total-hours", type=float, default=22.0, help="timpul total de antrenare, peste toate rulările")
    ap.add_argument("--max-hours", type=float, default=11.0, help="cât durează cel mult rularea asta")
    ap.add_argument("--batch", type=int, default=32, help="secvențe pe placă la un pas mic")
    ap.add_argument("--accum", type=int, default=3)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-minutes", type=float, default=30)
    ap.add_argument("--tiny", action="store_true", help="model minuscul, pentru teste")
    ap.add_argument("--no-compile", action="store_true")
    return ap.parse_args()


def lr_at(step, progress, args):
    warm = min(1.0, (step + 1) / args.warmup)
    floor = 0.08
    return args.lr * warm * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0))))


def split_params(model):
    matrices, embeddings, others = [], [], []
    for name, p in model.named_parameters():
        if name.startswith("emb."):
            embeddings.append(p)
        elif p.dim() == 2:
            matrices.append(p)
        else:
            others.append(p)
    return matrices, embeddings, others


def main():
    args = parse()
    started = time.time()
    ctx = Ctx()
    torch.manual_seed(1337)
    os.makedirs(args.out, exist_ok=True)

    data_dirs = [args.data] if args.data else ["/kaggle/input"]
    train_path = sorted(find_files("train.bin", data_dirs))[0]
    data_dir = os.path.dirname(train_path)
    tok = Tokenizer.from_file(os.path.join(data_dir, "tokenizer.json"))

    # cel mai avansat checkpoint găsit (din rularea de acum sau din cele atașate)
    best = None
    for path in find_files("ckpt.pt", [args.out, args.resume_dir]):
        c = torch.load(path, map_location="cpu", weights_only=False)
        if best is None or c["train_seconds"] > best["train_seconds"]:
            best = c
            ctx.log("checkpoint găsit:", path, f"pas {c['step']}, {c['train_seconds'] / 3600:.2f} h")

    if args.tiny:
        config = Config(vocab_size=tok.get_vocab_size(), dim=128, n_layers=2, n_heads=4, hidden=256, max_len=args.seq)
    else:
        config = Config(vocab_size=tok.get_vocab_size(), max_len=args.seq)
    if best:
        config = Config(**best["config"])
    model = RoGPT(config).to(ctx.device)
    ctx.log(f"model: {model.num_params() / 1e6:.1f} M parametri, {ctx.world} plăci, date: {os.path.getsize(train_path) / 2e9:.2f} mld. tokeni")

    matrices, embeddings, others = split_params(model)
    muon = Muon(matrices, lr=args.lr)
    adam = torch.optim.AdamW(
        [{"params": embeddings, "weight_decay": 0.01}, {"params": others, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95), fused=ctx.device.type == "cuda",
    )
    use_amp = ctx.device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    step, train_seconds, tokens = 0, 0.0, 0
    if best:
        model.load_state_dict(best["model"])
        muon.load_state_dict(best["muon"])
        adam.load_state_dict(best["adam"])
        scaler.load_state_dict(best["scaler"])
        step, train_seconds, tokens = best["step"], best["train_seconds"], best["tokens"]
        del best

    forward = model
    if use_amp and not args.no_compile:
        torch._dynamo.config.suppress_errors = True  # dacă nu se poate compila, merge necompilat
        forward = torch.compile(model)

    stream = TokenStream(train_path, args.batch, args.seq, ctx, seed=step + 11)
    val = np.memmap(os.path.join(data_dir, "val.bin"), dtype=np.uint16, mode="r")
    params = list(model.parameters())
    total_seconds = args.total_hours * 3600

    @torch.no_grad()
    def evaluate():
        losses = []
        n = min(24, (len(val) - 1) // (args.seq * args.batch))
        for i in range(max(n, 1)):
            chunk = np.asarray(val[i * args.seq * args.batch:(i + 1) * args.seq * args.batch + 1], dtype=np.int64)
            rows = (len(chunk) - 1) // args.seq
            x = torch.from_numpy(chunk[:rows * args.seq]).view(rows, args.seq).to(ctx.device)
            y = torch.from_numpy(chunk[1:rows * args.seq + 1]).view(rows, args.seq).to(ctx.device)
            with torch.autocast(ctx.device.type, dtype=torch.float16, enabled=use_amp):
                losses.append(model(x, y).item())
        return float(np.mean(losses))

    def save():
        if not ctx.main:
            return
        save_atomic({
            "model": model.state_dict(), "muon": muon.state_dict(), "adam": adam.state_dict(), "scaler": scaler.state_dict(),
            "step": step, "train_seconds": train_seconds, "tokens": tokens, "config": config.to_dict(),
        }, os.path.join(args.out, "ckpt.pt"))
        with open(os.path.join(args.out, "status.json"), "w") as f:
            json.dump({"step": step, "hours": train_seconds / 3600, "total_hours": args.total_hours,
                       "tokens": tokens, "done": train_seconds >= total_seconds}, f)

    def report():
        if not ctx.main:
            return
        loss = evaluate()
        ctx.log(f"== pas {step}: pierdere validare {loss:.4f} (perplexitate {math.exp(min(loss, 20)):.1f})")
        for prompt in PROMPTS:
            with torch.autocast(ctx.device.type, dtype=torch.float16, enabled=use_amp):
                out = generate(model, tok.encode(prompt).ids, max_new=60, stop=(0,))
            ctx.log("   ▸", prompt + tok.decode(out).replace("\n", " "))
        with open(os.path.join(args.out, "history.jsonl"), "a") as f:
            f.write(json.dumps({"step": step, "hours": train_seconds / 3600, "tokens": tokens, "val_loss": loss}) + "\n")

    loss_sum = torch.zeros((), device=ctx.device)
    loss_count = 0
    window_start, window_tokens = time.time(), 0
    last_save = time.time()
    while True:
        over = time.time() - started > args.max_hours * 3600 or train_seconds >= total_seconds
        train_seconds, stop = ctx.broadcast([train_seconds, float(over)])
        if stop:
            break
        t0 = time.time()
        lr = lr_at(step, train_seconds / total_seconds, args)
        for opt in (muon, adam):
            for group in opt.param_groups:
                group["lr"] = lr
        for _ in range(args.accum):
            x, y = next(stream)
            with torch.autocast(ctx.device.type, dtype=torch.float16, enabled=use_amp):
                loss = forward(x, y)
            scaler.scale(loss / args.accum).backward()
            loss_sum += loss.detach() / args.accum
        loss_count += 1
        ctx.sync_grads(params)
        scaler.unscale_(muon)
        scaler.unscale_(adam)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(muon)
        scaler.step(adam)
        scaler.update()
        muon.zero_grad(set_to_none=True)
        adam.zero_grad(set_to_none=True)

        step += 1
        batch_tokens = args.batch * args.seq * args.accum * ctx.world
        tokens += batch_tokens
        window_tokens += batch_tokens
        train_seconds += time.time() - t0

        if step % args.log_every == 0 or step <= 5:
            avg = loss_sum.item() / max(loss_count, 1)
            speed = window_tokens / max(time.time() - window_start, 1e-6)
            ctx.log(f"pas {step} | pierdere {avg:.4f} | lr {lr:.2e} | grad {float(norm):.2f} | {speed / 1000:.1f}k tok/s"
                    f" | {tokens / 1e9:.3f} mld. | {train_seconds / 3600:.2f}/{args.total_hours} h")
            loss_sum.zero_()
            loss_count, window_start, window_tokens = 0, time.time(), 0

        if ctx.broadcast([float(time.time() - last_save > args.save_minutes * 60)])[0]:
            save()
            report()
            last_save = time.time()
            window_start, window_tokens = time.time(), 0

    save()
    report()
    ctx.log(f"oprit la {train_seconds / 3600:.2f} h din {args.total_hours} h, {tokens / 1e9:.2f} mld. tokeni")
    ctx.close()


if __name__ == "__main__":
    main()
