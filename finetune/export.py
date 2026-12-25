"""Unește adaptorul cu modelul de bază și face fișierul GGUF (4 biți) pentru calculator."""
import argparse
import glob
import os
import shutil

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

from unsloth import FastModel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="folderul adaptorului")
    ap.add_argument("--out", default="/kaggle/working/gguf")
    ap.add_argument("--report", default="/kaggle/working/eval-rogpt.json")
    args = ap.parse_args()

    adapter = os.path.abspath(args.model)
    out = os.path.abspath(args.out)
    model, tokenizer = FastModel.from_pretrained(model_name=adapter, max_seq_length=2048, load_in_4bit=False)
    os.chdir("/tmp")
    model.save_pretrained_gguf("/tmp/rogpt-gguf", tokenizer, quantization_method="q4_k_m")

    os.makedirs(out, exist_ok=True)
    found = [p for p in glob.glob("/tmp/**/*.gguf", recursive=True)
             if "q4_k_m" in p.lower() or "mmproj" in p.lower()]
    assert found, "nu găsesc fișierul GGUF"
    for path in found:
        shutil.copy(path, out)
        print(path, f"{os.path.getsize(path) / 1e9:.2f} GB")

    try:
        upload(out, args.report)
    except Exception as error:  # modelul rămâne oricum în rezultatele rulării
        print("încărcarea pe Hugging Face nu a reușit:", type(error).__name__, error)


CARD = """---
license: cc-by-nc-4.0
language: [ro]
base_model: google/gemma-4-E4B-it
tags: [romanian, gguf]
---

# RoGPT

Gemma 4 E4B, antrenat în plus pe română. Cod și detalii: https://github.com/andrei1000z/RoGPT

Gemma 4 e publicat de Google cu licență Apache 2.0. Exemplele de antrenare sunt din seturile OpenLLM-Ro
(CC BY-NC 4.0), așa că modelul e doar pentru folosire necomercială.
"""


def upload(out, report):
    """Publică fișierul pe Hugging Face, dar numai dacă notebook-ul are secretul HF_TOKEN."""
    try:
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        print("fără secretul HF_TOKEN: modelul rămâne în rezultatele rulării, nu se publică")
        return
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    repo = f"{api.whoami()['name']}/RoGPT-GGUF"
    api.create_repo(repo, exist_ok=True)
    api.upload_file(path_or_fileobj=CARD.encode(), path_in_repo="README.md", repo_id=repo)
    for path in glob.glob(os.path.join(out, "*.gguf")):
        if "mmproj" not in path.lower():  # chatul e doar text
            api.upload_file(path_or_fileobj=path, path_in_repo="rogpt-q4.gguf", repo_id=repo)
    if report and os.path.exists(report):
        api.upload_file(path_or_fileobj=report, path_in_repo="eval.json", repo_id=repo)
    print(f"publicat: https://huggingface.co/{repo}")


if __name__ == "__main__":
    main()
