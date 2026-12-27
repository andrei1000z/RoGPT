"""Face docs/RoGPT-Windows.zip din scriptul de pornire și interfața de chat."""
import pathlib
import zipfile

root = pathlib.Path(__file__).resolve().parent.parent
redirect = '<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0; url=chat/"><title>RoGPT</title>\n'
files = [(root / "app/porneste-rogpt.bat", "porneste-rogpt.bat"), (root / "docs/favicon.svg", "web/favicon.svg")]
files += [(p, f"web/chat/{p.relative_to(root / 'docs/chat').as_posix()}") for p in sorted((root / "docs/chat").rglob("*")) if p.is_file()]
with zipfile.ZipFile(root / "docs/RoGPT-Windows.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for source, name in files:
        z.writestr(zipfile.ZipInfo(f"RoGPT/{name}", (2026, 12, 27, 0, 0, 0)), source.read_bytes(), zipfile.ZIP_DEFLATED)
    z.writestr(zipfile.ZipInfo("RoGPT/web/index.html", (2026, 12, 27, 0, 0, 0)), redirect, zipfile.ZIP_DEFLATED)
print(len(files) + 1, "fișiere,", (root / "docs/RoGPT-Windows.zip").stat().st_size // 1024, "KB")
