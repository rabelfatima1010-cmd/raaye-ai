"""Train the classical baselines, pick the best on validation, report on test.

Usage:
    python scripts/prepare_data.py   # once
    python scripts/train_baseline.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import pandas as pd

from raaye.baseline import build_model, evaluate

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

CANDIDATES = [
    ("majority", None),
    ("logreg", 0.5),
    ("logreg", 1.0),
    ("logreg", 4.0),
    ("linear_svm", 0.1),
    ("linear_svm", 0.3),
    ("linear_svm", 1.0),
]


def main() -> None:
    train = pd.read_parquet(DATA / "train.parquet")
    val = pd.read_parquet(DATA / "val.parquet")
    test = pd.read_parquet(DATA / "test.parquet")

    runs = []
    for kind, C in CANDIDATES:
        model = build_model(kind, C=C or 1.0)
        start = time.perf_counter()
        model.fit(train["text_norm"], train["label"])
        seconds = time.perf_counter() - start
        val_metrics = evaluate(model, val)
        runs.append({"kind": kind, "C": C, "model": model, "val": val_metrics, "fit_seconds": seconds})
        print(f"{kind:<11} C={C!s:<4} val macro-F1={val_metrics['macro_f1']:.4f} acc={val_metrics['accuracy']:.4f} ({seconds:.1f}s)")

    # Pick on validation only; the test set is touched once, at the end.
    best = max(runs, key=lambda r: r["val"]["macro_f1"])
    test_metrics = evaluate(best["model"], test)
    majority = next(r for r in runs if r["kind"] == "majority")
    majority_test = evaluate(majority["model"], test)

    # Ablation: same model trained on raw text, to measure what normalization adds.
    raw_model = build_model(best["kind"], C=best["C"] or 1.0)
    raw_model.fit(train["text"], train["label"])
    raw_test = evaluate(raw_model, test, text_col="text")

    MODELS.mkdir(exist_ok=True)
    joblib.dump(best["model"], MODELS / "baseline.joblib")

    REPORTS.mkdir(exist_ok=True)
    summary = {
        "selected": {"kind": best["kind"], "C": best["C"]},
        "validation": [
            {"kind": r["kind"], "C": r["C"], "macro_f1": r["val"]["macro_f1"], "accuracy": r["val"]["accuracy"]}
            for r in runs
        ],
        "test": test_metrics,
        "test_majority_class": {"macro_f1": majority_test["macro_f1"], "accuracy": majority_test["accuracy"]},
        "test_without_normalization": {"macro_f1": raw_test["macro_f1"], "accuracy": raw_test["accuracy"]},
    }
    (REPORTS / "baseline.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (REPORTS / "baseline.md").write_text(_markdown(summary), encoding="utf-8")
    print(f"\nSelected {best['kind']} C={best['C']}: test macro-F1={test_metrics['macro_f1']:.4f} acc={test_metrics['accuracy']:.4f}")
    print(f"Without normalization: test macro-F1={raw_test['macro_f1']:.4f}")
    print(f"Report written to {REPORTS / 'baseline.md'}")


def _markdown(s: dict) -> str:
    t = s["test"]
    lines = [
        "# Baseline results",
        "",
        "TF-IDF (word 1-2 grams + character 2-5 grams) with a linear classifier, "
        "trained on normalized text. Model chosen on the validation split; "
        "test split used once.",
        "",
        "## Validation sweep",
        "",
        "| Model | C | Macro-F1 | Accuracy |",
        "|---|---|---|---|",
    ]
    for r in s["validation"]:
        lines.append(f"| {r['kind']} | {r['C'] if r['C'] is not None else '-'} | {r['macro_f1']:.4f} | {r['accuracy']:.4f} |")
    sel = s["selected"]
    lines += [
        "",
        f"## Test set: {sel['kind']} (C={sel['C']})",
        "",
        f"- Macro-F1: **{t['macro_f1']:.4f}**",
        f"- Accuracy: **{t['accuracy']:.4f}**",
        f"- Majority-class floor: macro-F1 {s['test_majority_class']['macro_f1']:.4f}, "
        f"accuracy {s['test_majority_class']['accuracy']:.4f}",
        f"- Same model without text normalization: macro-F1 "
        f"{s['test_without_normalization']['macro_f1']:.4f}, "
        f"accuracy {s['test_without_normalization']['accuracy']:.4f}",
        "",
        "| Class | Precision | Recall | F1 | Support |",
        "|---|---|---|---|---|",
    ]
    for label in t["confusion_matrix"]["labels"]:
        c = t["per_class"][label]
        lines.append(f"| {label} | {c['precision']:.3f} | {c['recall']:.3f} | {c['f1-score']:.3f} | {int(c['support'])} |")
    lines += ["", "### By source", "", "| Source | Rows | Macro-F1 | Accuracy |", "|---|---|---|---|"]
    for src, m in t["by_source"].items():
        lines.append(f"| {src} | {m['rows']} | {m['macro_f1']:.4f} | {m['accuracy']:.4f} |")
    labels = t["confusion_matrix"]["labels"]
    lines += ["", "### Confusion matrix (rows = true, columns = predicted)", "", "| | " + " | ".join(labels) + " |", "|---" * (len(labels) + 1) + "|"]
    for label, row in zip(labels, t["confusion_matrix"]["matrix"]):
        lines.append(f"| **{label}** | " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
