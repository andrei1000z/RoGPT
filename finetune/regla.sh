#!/bin/bash
# Reglaj fără reantrenare: cât din adaptor păstrăm ca RoGPT să nu strice ce știa Gemma 4.
# Se rulează din run.sh când input-ul e rezultatul antrenării complete.
set -e
cd "$(dirname "$0")"
src=$(dirname "$(find /kaggle/input -path '*rogpt-lora/adapter_config.json' | head -1)")
[ -f "$src/adapter_config.json" ] || { echo "nu găsesc adaptorul rogpt-lora în input"; exit 1; }

echo "== diagnostic: Gemma 4 neatins =="
python eval.py --rapid --out /tmp/baza.json || echo "diagnostic eșuat"
echo "== diagnostic: RoGPT întreg =="
python eval.py --rapid --model "$src" --out /tmp/intreg.json || echo "diagnostic eșuat"
echo "== diagnostic: RoGPT întreg, fără <bos> =="
python eval.py --rapid --fara-bos --model "$src" --out /tmp/fara-bos.json || echo "diagnostic eșuat"

for strength in 0.75 0.5 0.25; do
  echo "== adaptor la $strength =="
  out=/kaggle/working/rogpt-lora-$strength
  cp -r --no-preserve=mode "$src" "$out"
  python scale.py "$out" "$strength"
  # eval-baza.json: cifrele Gemma 4 neatins, măsurate în prima rulare
  if python eval.py --model "$out" --out "/kaggle/working/eval-$strength.json" --compare eval-baza.json; then
    python export.py --model "$out" --report "/kaggle/working/eval-$strength.json" \
      || echo "export eșuat; adaptorul e salvat, se poate exporta separat"
    break
  fi
  rm -rf "$out"
done
