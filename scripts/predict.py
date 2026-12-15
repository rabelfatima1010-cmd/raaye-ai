"""Try the trained baseline on your own sentences.

Usage:
    python scripts/predict.py "khana bohat acha tha" "delivery bohat late thi"
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib

from raaye.normalize import normalize_text

MODEL = Path(__file__).resolve().parents[1] / "models" / "baseline.joblib"


def main(texts: list[str]) -> None:
    model = joblib.load(MODEL)
    normalized = [normalize_text(t) for t in texts]
    labels = model.predict(normalized)
    probs = model.predict_proba(normalized) if hasattr(model, "predict_proba") else None
    for i, (text, label) in enumerate(zip(texts, labels)):
        conf = f" ({probs[i].max():.0%})" if probs is not None else ""
        print(f"{label:<9}{conf:>7}  {text}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["khana bohat acha tha", "delivery bohat late thi, paise zaya ho gaye"])
