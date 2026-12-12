"""Deterministic STORED zip of the images labels.csv names, sorted by name, fixed 1980-01-01 timestamps, mode 0644.

Usage: python3 -I datasets/volcashdb-2025/build_images_zip.py datasets/volcashdb-2025/labels.csv datasets/volcashdb-2025/raw/particles datasets/volcashdb-2025/images-labelled.zip
"""
import csv, hashlib, sys, zipfile
from pathlib import Path

labels, src, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
with labels.open(newline="", encoding="utf-8") as fh:
    names = sorted({row["file"] for row in csv.DictReader(fh)})
tmp = out.with_suffix(".zip.part")
with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
    for name in names:
        info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
        info.compress_type = zipfile.ZIP_STORED
        info.create_system = 3
        info.external_attr = (0o100644 & 0xFFFF) << 16
        with (src / name).open("rb") as fin, zf.open(info, "w", force_zip64=True) as fout:
            while chunk := fin.read(1 << 20):
                fout.write(chunk)
tmp.replace(out)
h = hashlib.sha256()
with out.open("rb") as fh:
    while chunk := fh.read(1 << 22):
        h.update(chunk)
print(len(names), out.stat().st_size, h.hexdigest())
