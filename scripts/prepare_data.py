"""Download the public datasets, clean them and write train/val/test splits.

Usage:
    python scripts/prepare_data.py
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from raaye.data import clean, load_raw, split

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "processed"


def main() -> None:
    raw = load_raw(RAW_DIR)
    df, report = clean(raw)
    splits = split(df)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, part in splits.items():
        part.to_parquet(OUT_DIR / f"{name}.parquet", index=False)

    stats = {
        "cleaning": asdict(report),
        "splits": {name: len(part) for name, part in splits.items()},
        "by_source_label": df.groupby(["source", "label"]).size().unstack(fill_value=0).to_dict("index"),
        "by_script": df["script"].value_counts().to_dict(),
    }
    (OUT_DIR / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
