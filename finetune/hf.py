"""Publicarea modelului pe Hugging Face, cu secretul HF_TOKEN din Kaggle."""
import glob
import os

CARD = """---
license: cc-by-nc-4.0
language: [ro]
base_model: google/gemma-4-E4B-it
tags: [romanian, gguf]
---

# RoGPT

Gemma 4 E4B, antrenat în plus pe română (se păstrează 75% din adaptor). Cod și detalii: https://github.com/andrei1000z/RoGPT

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
