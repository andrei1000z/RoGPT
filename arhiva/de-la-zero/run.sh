#!/bin/bash
# Se rulează identic de fiecare dată pe Kaggle: reia antrenarea de unde a rămas.
# Când antrenarea de bază e completă, face partea de conversație și exportul pentru site.
set -e
cd "$(dirname "$0")"
OUT=${OUT:-/kaggle/working}
TOTAL_HOURS=${TOTAL_HOURS:-23}   # timp de antrenare de bază, peste toate rulările
RUN_HOURS=${RUN_HOURS:-11.3}     # o sesiune Kaggle se oprește forțat la 12 h
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
NGPU=$(python -c "import torch; print(max(1, torch.cuda.device_count()))")
nvidia-smi -L || true
start=$(date +%s)
python -m torch.distributed.run --nproc_per_node=$NGPU train.py --out "$OUT" --total-hours "$TOTAL_HOURS" --max-hours "$RUN_HOURS"
done_flag=$(python -c "import json; print(json.load(open('$OUT/status.json'))['done'])")
used=$(( $(date +%s) - start ))
if [ "$done_flag" = "True" ] && [ $used -lt 36000 ]; then
  python -m torch.distributed.run --nproc_per_node=$NGPU sft.py --out "$OUT" --max-hours 1.2
  pip install -q "onnx>=1.18" "onnxruntime>=1.23" onnx-ir
  python export_web.py --model "$OUT/model.pt" --out "$OUT/web"
  echo "TOTUL GATA: $OUT/rogpt-web.zip"
else
  echo "Antrenarea nu e completă încă. Mai pornește o dată notebook-ul, cu rezultatul rulării acesteia atașat."
fi
