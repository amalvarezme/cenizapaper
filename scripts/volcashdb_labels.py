"""Derive datasets/volcashdb-2025/labels.csv from the VolcAshDB 2025 figshare release.

Source: figshare collection doi 10.6084/m9.figshare.c.7644656 (CC-BY-4.0),
downloaded into ``datasets/volcashdb-2025/raw/`` (gitignored):

    Particle_features.xlsx   sheet "Particles": three header rows (group,
                             feature family, column name), then one row per
                             particle; the main type is one-hot over four
                             columns ("altered material", "free crystal",
                             "juvenile", "lithic"), 100 = assigned, 0 = not.
    particles_backup.json    MongoDB export, one record per particle; gives
                             each particle's ``sample_code`` and its
                             ``main_type`` / ``sub_type`` for cross-checking.
    particles/               11,808 PNG images, after unzipping particles.zip.

Output ``labels.csv`` has one row per particle that carries a main type, with
the columns ``file,label,sub_type,sample,volcano``:

    file      image filename relative to raw/particles/
    label     the source's main-type name, verbatim (one of the four above)
    sub_type  the source's sub-type, verbatim
    sample    the source's sample_code (e.g. ``MAR-47-DB6_1``), the grouping unit
    volcano   the xlsx ``volc_name``

Particles with no main type (all four one-hot cells 0) are excluded and
counted in the summary: in the 2025 release they are exactly the laboratory
experimental samples (sample codes containing ``-EXP``), which carry no
particle-type annotation.

Every row is cross-checked: the xlsx main type and sub-type must equal the
JSON record's, the xlsx filename prefix must equal the JSON sample_code, and
the image must exist. Any disagreement aborts with a non-zero exit.

Deterministic: there is no random step, so no seed is involved; rows are
written sorted by ``file`` with ``\\n`` line endings, so the same download gives
the same bytes. A JSON summary (counts, mismatches, output sha256) goes to
stdout.

The inputs are untrusted downloads: run this file from outside the data
folder, in isolated mode, with the workspace environment (it needs openpyxl):

    .micromamba/envs/papersmith/bin/python -I scripts/volcashdb_labels.py \\
        --raw datasets/volcashdb-2025/raw --out datasets/volcashdb-2025/labels.csv
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

from openpyxl import load_workbook

MAIN_TYPES = ("altered material", "free crystal", "juvenile", "lithic")
HEADER_ROWS = 3  # group, feature family, column name
COLUMNS = ("file", "label", "sub_type", "sample", "volcano")


def _blank(value) -> bool:
    return value is None or (isinstance(value, str) and value.strip() in ("", "NA", "nan"))


def _assigned(value) -> bool:
    """One-hot cell: 100 (int or text) is assigned, 0 / '0' / blank is not."""
    if _blank(value):
        return False
    number = float(value)
    if number not in (0.0, 100.0):
        raise ValueError(f"unexpected one-hot value {value!r}")
    return number == 100.0


def read_xlsx(path: Path) -> list[dict]:
    workbook = load_workbook(path, read_only=True, data_only=True)
    sheet = workbook["Particles"]
    rows = sheet.iter_rows(values_only=True)
    header = None
    for index, row in enumerate(rows):
        if index == HEADER_ROWS - 1:
            header = [str(cell) if cell is not None else "" for cell in row]
            break
    missing = [name for name in ("Image filenames", "volc_name", "sub_type", *MAIN_TYPES) if name not in header]
    if missing:
        raise SystemExit(f"xlsx header lacks columns {missing}")
    position = {name: header.index(name) for name in header if name}
    records = []
    for row in rows:
        if all(cell is None for cell in row):
            continue
        records.append({name: row[col] for name, col in position.items()})
    workbook.close()
    return records


def build(raw: Path) -> tuple[list[dict], dict]:
    xlsx = read_xlsx(raw / "Particle_features.xlsx")
    with open(raw / "particles_backup.json", encoding="utf-8") as handle:
        backup = {record["imgURL"]: record for record in json.load(handle)}
    images = {p.name for p in (raw / "particles").iterdir() if p.suffix.lower() == ".png"}

    xlsx_files = [str(r["Image filenames"]).strip() for r in xlsx]
    duplicated = [f for f, n in collections.Counter(xlsx_files).items() if n > 1]
    summary = {
        "xlsx_rows": len(xlsx),
        "xlsx_duplicate_files": len(duplicated),
        "images": len(images),
        "json_records": len(backup),
        "xlsx_rows_with_image": sum(f in images for f in set(xlsx_files)),
        "images_without_xlsx_row": len(images - set(xlsx_files)),
        "xlsx_rows_without_image": len(set(xlsx_files) - images),
        "xlsx_rows_without_json": len(set(xlsx_files) - set(backup)),
    }
    errors: list[str] = []
    out: list[dict] = []
    unlabelled = collections.Counter()
    for record, name in zip(xlsx, xlsx_files):
        assigned = [t for t in MAIN_TYPES if _assigned(record[t])]
        entry = backup.get(name)
        if entry is None:
            errors.append(f"{name}: no JSON record")
            continue
        sample = entry["sample_code"]
        json_types = [t for t in MAIN_TYPES if entry["main_type"].get(t)]
        if json_types != assigned:
            errors.append(f"{name}: xlsx main type {assigned} != JSON {json_types}")
        if not name.startswith(sample + "_"):
            errors.append(f"{name}: filename prefix does not match sample_code {sample}")
        if name not in images:
            errors.append(f"{name}: image missing")
        if len(assigned) > 1:
            errors.append(f"{name}: several main types {assigned}")
            continue
        if not assigned:
            unlabelled[sample] += 1
            continue
        sub_type = "" if _blank(record["sub_type"]) else str(record["sub_type"]).strip()
        json_sub = (entry.get("sub_type") or "").strip()
        if sub_type != json_sub:
            errors.append(f"{name}: xlsx sub_type {sub_type!r} != JSON {json_sub!r}")
        out.append({
            "file": name,
            "label": assigned[0],
            "sub_type": sub_type,
            "sample": sample,
            "volcano": str(record["volc_name"]).strip(),
        })
    out.sort(key=lambda r: r["file"])
    summary.update({
        "rows_written": len(out),
        "rows_without_main_type": sum(unlabelled.values()),
        "samples_without_main_type": len(unlabelled),
        "unlabelled_samples_all_exp": all("-EXP" in s for s in unlabelled),
        "classes": dict(sorted(collections.Counter(r["label"] for r in out).items())),
        "sub_types": {
            label: dict(sorted(collections.Counter(r["sub_type"] for r in out if r["label"] == label).items()))
            for label in MAIN_TYPES
        },
        "samples": len({r["sample"] for r in out}),
        "volcanoes": len({r["volcano"] for r in out}),
        "errors": len(errors),
    })
    if errors:
        summary["first_errors"] = errors[:20]
    return out, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--raw", type=Path, default=Path("datasets/volcashdb-2025/raw"))
    parser.add_argument("--out", type=Path, default=Path("datasets/volcashdb-2025/labels.csv"))
    args = parser.parse_args(argv)

    rows, summary = build(args.raw)
    if summary["errors"]:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 1
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    data = buffer.getvalue().encode("utf-8")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(data)
    summary["out"] = str(args.out)
    summary["sha256"] = hashlib.sha256(data).hexdigest()
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
