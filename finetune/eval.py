"""Compară modelul de bază cu RoGPT: întrebări grilă, probleme și cod, toate în română."""
import argparse
import json
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

from unsloth import FastModel
from unsloth.chat_templates import get_chat_template
import torch
from datasets import load_dataset

from checks import CODE_TASKS, code_passes, number
from train import BASE

SAMPLES = ["Cine ești?", "Explică-mi pe scurt cum se formează curcubeul.",
           "Scrie un mesaj politicos prin care cer o amânare pentru o temă.", "Care este capitala Franței?",
           "Scrie o poezie scurtă despre iarnă în București.",
           "Continuă povestea: În noaptea aceea, tramvaiul 41 n-a mai oprit în nicio stație."]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=BASE, help="modelul de bază sau folderul adaptorului")
    ap.add_argument("--out", required=True)
    ap.add_argument("--arc", type=int, default=400)
    ap.add_argument("--gsm", type=int, default=100)
    ap.add_argument("--compare", help="rezultatele modelului de bază")
    ap.add_argument("--rapid", action="store_true", help="doar testele de cod și mostrele")
    ap.add_argument("--fara-bos", action="store_true", help="pentru diagnostic: fără <bos> la început")
    args = ap.parse_args()

    model, tokenizer = FastModel.from_pretrained(model_name=args.model, max_seq_length=2048, load_in_4bit=True)
    tokenizer = get_chat_template(tokenizer, chat_template="gemma-4")
    FastModel.for_inference(model)
    tok = getattr(tokenizer, "tokenizer", tokenizer)

    def encode(question):
        text = tokenizer.apply_chat_template([{"role": "user", "content": question}], tokenize=False,
                                             add_generation_prompt=True)
        if args.fara_bos:
            text = text.removeprefix("<bos>")
        return tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)

    @torch.inference_mode()
    def reply(question, limit):
        inputs = encode(question)
        out = model.generate(**inputs, max_new_tokens=limit, do_sample=False)
        return tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    result = {"model": args.model}
    if not args.rapid:
        right = total = 0
        with torch.inference_mode():
            for row in load_dataset("OpenLLM-Ro/ro_arc_challenge", split="test").select(range(args.arc)):
                letters = [c for c in "ABCDE" if row.get(f"option_{c.lower()}")]
                if row["answer"] not in letters:
                    continue
                options = "\n".join(f"{c}) {row[f'option_{c.lower()}']}" for c in letters)
                logits = model(**encode(f"{row['instruction']}\n{options}\nRăspunde doar cu litera.")).logits[0, -1]
                ids = [tok.encode(c, add_special_tokens=False)[-1] for c in letters]
                right += letters[int(logits[ids].argmax())] == row["answer"]
                total += 1
        result["arc"] = right / total
        print(f"grilă (ARC): {result['arc']:.1%} din {total}", flush=True)

        rows = load_dataset("OpenLLM-Ro/ro_gsm8k", split="test").select(range(args.gsm))
        good = sum(number(reply(r["question"], 500)) == number(r["answer"].split("###")[-1]) for r in rows)
        result["gsm8k"] = good / len(rows)
        print(f"probleme de matematică: {result['gsm8k']:.1%} din {len(rows)}", flush=True)

    passed = 0
    for what, tests in CODE_TASKS:
        answer = reply(f"Scrie în Python funcția {what}. Dă doar codul.", 400)
        ok = code_passes(answer, tests)
        passed += ok
        if not ok:  # ca să vedem în log de ce pică
            print(f"--- pică: {what}\n{answer[:600]}\n---", flush=True)
    result["code"] = passed / len(CODE_TASKS)
    print(f"cod: {passed}/{len(CODE_TASKS)}", flush=True)

    result["samples"] = {q: reply(q, 250) for q in SAMPLES}
    for q, a in result["samples"].items():
        print(f"\n> {q}\n{a}", flush=True)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    if args.compare:
        with open(args.compare, encoding="utf-8") as f:
            base = json.load(f)
        keys = ("arc", "gsm8k", "code")
        for k in keys:
            print(f"{k}: bază {base[k]:.1%} -> RoGPT {result[k]:.1%}")
        # publicăm doar dacă grilă + matematică ies mai bune și nimic nu s-a stricat serios
        # (codul are doar 10 probleme, deci toleranța e de o problemă)
        better = (result["arc"] >= base["arc"] - 0.03 and result["gsm8k"] >= base["gsm8k"] - 0.03
                  and result["code"] >= base["code"] - 0.1 - 1e-9
                  and result["arc"] + result["gsm8k"] > base["arc"] + base["gsm8k"])
        print("VERDICT:", "mai bun, îl publicăm" if better else "nu e mai bun decât baza")
        sys.exit(0 if better else 3)


if __name__ == "__main__":
    main()
