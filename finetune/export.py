"""Unește adaptorul cu modelul de bază și face fișierul GGUF (4 biți) pentru calculator."""
import argparse
import glob
import os
import shutil

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

from unsloth import FastModel

from hf import upload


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


if __name__ == "__main__":
    main()
