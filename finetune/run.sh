#!/bin/bash
# Un notebook Kaggle cu GPU T4, rulat de două ori.
# Prima dată: test de fum, testează modelul de bază, antrenează ~9 h.
# A doua oară (cu rezultatul primei rulări adăugat ca input): continuă, testează, exportă.
set -e
cd "$(dirname "$0")"
# fișierul GGUF există deja: rămâne doar urcarea lui (merge și fără placă video)
model=$(find /kaggle/input -iname '*q4_k_m.gguf' 2>/dev/null | head -1)
if [ -n "$model" ]; then
  python urca.py "$(dirname "$model")"
  echo GATA
  exit 0
fi

pip install -q -U unsloth trl datasets huggingface_hub 2>&1 | tail -3

# valloss.json există doar după antrenarea completă: atunci facem reglajul, nu mai antrenăm
if [ -n "$(find /kaggle/input -name valloss.json 2>/dev/null | head -1)" ]; then
  bash regla.sh
  echo GATA
  exit 0
fi

previous=$(find /kaggle/input -type d -name 'checkpoint-*' 2>/dev/null | head -1)
if [ -z "$previous" ]; then
  echo "== test de fum (antrenare, reluare, evaluare) =="
  python train.py --smoke --max-steps 12 --out /tmp/smoke
  python train.py --smoke --max-steps 18 --out /tmp/smoke
  python eval.py --model /tmp/smoke/rogpt-lora --arc 10 --gsm 2 --out /tmp/smoke/eval.json
  echo "== modelul de bază =="
  python eval.py --out /kaggle/working/eval-baza.json
  echo "== antrenare, partea 1 =="
  python train.py --max-hours 9.0
else
  echo "== antrenare, partea 2 =="
  python train.py --max-hours 8
  python valloss.py --model /kaggle/working/rogpt-lora || echo "val loss nu s-a putut calcula"
  base=$(find /kaggle/input -name eval-baza.json | head -1)
  if python eval.py --model /kaggle/working/rogpt-lora --out /kaggle/working/eval-rogpt.json --compare "$base"; then
    python export.py --model /kaggle/working/rogpt-lora || echo "export eșuat; adaptorul e salvat, se poate exporta separat"
  fi
fi
echo GATA
