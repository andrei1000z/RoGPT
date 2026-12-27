"""Urcă pe Hugging Face modelul exportat la o rulare anterioară: urca.py <folderul cu .gguf>."""
import glob
import sys

from hf import upload

reports = glob.glob("/kaggle/input/**/eval-0.*.json", recursive=True)
upload(sys.argv[1], reports[0] if reports else None)
