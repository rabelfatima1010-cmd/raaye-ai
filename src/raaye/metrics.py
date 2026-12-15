"""One scoring function for every model, so results are directly comparable."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from raaye.labels import SENTIMENT_LABELS


def score(df: pd.DataFrame, pred: Sequence[str]) -> dict:
    """Overall, per-class and per-source metrics for predicted label names."""
    pred = np.asarray(pred)
    gold = df["label"].to_numpy()
    result = {
        "accuracy": accuracy_score(gold, pred),
        "macro_f1": f1_score(gold, pred, labels=SENTIMENT_LABELS, average="macro", zero_division=0),
        "per_class": classification_report(
            gold, pred, labels=SENTIMENT_LABELS, output_dict=True, zero_division=0
        ),
        "confusion_matrix": {
            "labels": SENTIMENT_LABELS,
            "matrix": confusion_matrix(gold, pred, labels=SENTIMENT_LABELS).tolist(),
        },
        "by_source": {},
    }
    sources = df["source"].to_numpy()
    for source in sorted(set(sources)):
        mask = sources == source
        present = sorted(set(gold[mask]))
        result["by_source"][source] = {
            "rows": int(mask.sum()),
            "accuracy": accuracy_score(gold[mask], pred[mask]),
            "macro_f1": f1_score(gold[mask], pred[mask], labels=present, average="macro", zero_division=0),
        }
    return result
