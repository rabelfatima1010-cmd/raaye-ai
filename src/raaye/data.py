"""Load public sentiment datasets, map them to one schema, clean and split.

Every source is turned into rows of (text, label, source) where label is one
of SENTIMENT_LABELS. Adding a new dataset means adding one loader function
to SOURCES.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd
from sklearn.model_selection import train_test_split

from raaye.labels import SENTIMENT_LABELS
from raaye.normalize import detect_script, normalize_text

COLUMNS = ["text", "label", "source"]


def _load_roman_urdu() -> pd.DataFrame:
    """UCI Roman Urdu dataset: ~20k social media comments, 3 classes."""
    from datasets import load_dataset

    ds = load_dataset("community-datasets/roman_urdu", split="train")
    names = ds.features["sentiment"].names  # ['Positive', 'Negative', 'Neutral']
    df = ds.to_pandas()
    return pd.DataFrame(
        {
            "text": df["sentence"],
            "label": df["sentiment"].map(lambda i: names[i].lower()),
            "source": "roman_urdu_uci",
        }
    )


def _load_urdu_script() -> pd.DataFrame:
    """Urdu script news headlines and tweets, 2 classes (0 = neg, 1 = pos)."""
    from datasets import concatenate_datasets, load_dataset

    ds = load_dataset("sepidmnorozy/Urdu_sentiment")
    df = concatenate_datasets([ds[split] for split in ds]).to_pandas()
    return pd.DataFrame(
        {
            "text": df["text"],
            "label": df["label"].map({0: "negative", 1: "positive"}),
            "source": "urdu_script",
        }
    )


SOURCES: dict[str, Callable[[], pd.DataFrame]] = {
    "roman_urdu_uci": _load_roman_urdu,
    "urdu_script": _load_urdu_script,
}


@dataclass
class CleanReport:
    raw_rows: int
    empty_or_short: int
    exact_duplicates: int
    conflicting_labels: int
    final_rows: int


def load_raw(raw_dir: Path) -> pd.DataFrame:
    """Load every source, caching each one under raw_dir as parquet."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for name, loader in SOURCES.items():
        cache = raw_dir / f"{name}.parquet"
        if cache.exists():
            df = pd.read_parquet(cache)
        else:
            df = loader()[COLUMNS]
            df.to_parquet(cache, index=False)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def clean(df: pd.DataFrame, min_chars: int = 3) -> tuple[pd.DataFrame, CleanReport]:
    """Normalize text, drop junk, duplicates and texts with conflicting labels."""
    raw_rows = len(df)
    df = df.dropna(subset=["text", "label"]).copy()
    df = df[df["label"].isin(SENTIMENT_LABELS)]
    df["text_norm"] = df["text"].map(normalize_text)

    short = df["text_norm"].str.len() < min_chars
    empty_or_short = int(short.sum())
    df = df[~short]

    before = len(df)
    df = df.drop_duplicates(subset=["text_norm", "label"])
    exact_duplicates = before - len(df)

    # The same text labelled differently is label noise: drop every copy.
    label_counts = df.groupby("text_norm")["label"].transform("nunique")
    conflicting = label_counts > 1
    conflicting_labels = int(conflicting.sum())
    df = df[~conflicting]

    df["script"] = df["text_norm"].map(detect_script)
    df = df.reset_index(drop=True)
    report = CleanReport(
        raw_rows=raw_rows,
        empty_or_short=empty_or_short,
        exact_duplicates=exact_duplicates,
        conflicting_labels=conflicting_labels,
        final_rows=len(df),
    )
    return df, report


def split(
    df: pd.DataFrame, val_size: float = 0.1, test_size: float = 0.1, seed: int = 42
) -> dict[str, pd.DataFrame]:
    """Stratified train/val/test split that keeps source and label ratios."""
    strata = df["source"] + "|" + df["label"]
    train_val, test = train_test_split(
        df, test_size=test_size, stratify=strata, random_state=seed
    )
    strata_tv = train_val["source"] + "|" + train_val["label"]
    train, val = train_test_split(
        train_val,
        test_size=val_size / (1 - test_size),
        stratify=strata_tv,
        random_state=seed,
    )
    return {
        "train": train.reset_index(drop=True),
        "val": val.reset_index(drop=True),
        "test": test.reset_index(drop=True),
    }
