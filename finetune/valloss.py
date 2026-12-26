"""Val loss: pierderea pe exemple nevăzute la antrenare, pentru Gemma 4 neatins și pentru RoGPT."""
import argparse
import json
import os
import random

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

START, END = "<|turn>model\n", "<turn|>"


def pieces(text):
    """Textul unei conversații -> [(bucată, se_socotește)], se socotesc doar răspunsurile modelului."""
    first, *rest = text.removeprefix("<bos>").split(START)  # encode() pune singur <bos>
    out = [(first, False)]
    for part in rest:
        answer, end, after = part.partition(END)
        out += [(START, False), (answer + end, True), (after, False)]
    return [(t, keep) for t, keep in out if t]


def encode(tok, text, limit=2048):
    ids, labels = [tok.bos_token_id], [-100]
    for piece, keep in pieces(text):
        part = tok(piece, add_special_tokens=False).input_ids
        ids += part
        labels += part if keep else [-100] * len(part)
    return ids[:limit], labels[:limit]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="folderul adaptorului")
    ap.add_argument("--holdout", default="/kaggle/working/holdout.json")
    ap.add_argument("--out", default="/kaggle/working/valloss.json")
    ap.add_argument("--n", type=int, default=300)
    args = ap.parse_args()

    from unsloth import FastModel
    import torch

    with open(args.holdout, encoding="utf-8") as f:
        texts = json.load(f)
    random.Random(0).shuffle(texts)

    model, tokenizer = FastModel.from_pretrained(model_name=args.model, max_seq_length=2048, load_in_4bit=True)
    FastModel.for_inference(model)
    tok = getattr(tokenizer, "tokenizer", tokenizer)
    examples = [encode(tok, t) for t in texts[:args.n]]
    examples = [(i, lab) for i, lab in examples if any(x != -100 for x in lab[1:])]

    @torch.inference_mode()
    def loss():
        total = count = 0.0
        for ids, labels in examples:
            n = sum(x != -100 for x in labels[1:])
            out = model(input_ids=torch.tensor([ids], device=model.device),
                        labels=torch.tensor([labels], device=model.device), use_cache=False)
            total += float(out.loss) * n
            count += n
        return total / count

    result = {"n": len(examples), "val_rogpt": loss()}
    with model.disable_adapter():  # fără adaptor = Gemma 4 neatins
        result["val_base"] = loss()
    print(f"val loss pe {result['n']} exemple nevăzute: Gemma 4 {result['val_base']:.3f}"
          f" -> RoGPT {result['val_rogpt']:.3f}", flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
