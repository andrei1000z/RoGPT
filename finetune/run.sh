#!/bin/bash
# Un singur notebook Kaggle (GPU T4): testează baza, antrenează, testează din nou.
# „bash run.sh --smoke” face doar un test de câteva minute al antrenării.
set -e
cd "$(dirname "$0")"
pip install -q -U unsloth trl datasets
if [ "$1" = "--smoke" ]; then
  python train.py --smoke --out /kaggle/working/smoke
  python eval.py --model /kaggle/working/smoke/rogpt-lora --arc 20 --gsm 3 --out /kaggle/working/smoke/eval.json
  exit 0
fi
python eval.py --out /kaggle/working/eval-baza.json
python train.py --max-hours 8.5
python eval.py --model /kaggle/working/rogpt-lora --out /kaggle/working/eval-rogpt.json --compare /kaggle/working/eval-baza.json || true
