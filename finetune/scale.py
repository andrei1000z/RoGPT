"""Micșorează influența adaptorului: scale.py <folder> <tărie între 0 și 1>."""
import json
import sys

path, strength = sys.argv[1] + "/adapter_config.json", float(sys.argv[2])
with open(path, encoding="utf-8") as f:
    config = json.load(f)
scaled = lambda alpha: int(alpha * strength) if (alpha * strength).is_integer() else alpha * strength
config["lora_alpha"] = scaled(config["lora_alpha"])
config["alpha_pattern"] = {k: scaled(v) for k, v in (config.get("alpha_pattern") or {}).items()}
with open(path, "w", encoding="utf-8") as f:
    json.dump(config, f, indent=2)
print(f"adaptor la {strength}: lora_alpha = {config['lora_alpha']}", flush=True)
