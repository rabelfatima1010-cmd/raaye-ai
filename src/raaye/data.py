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


ENGLISH_PER_CLASS = 2500


def _load_english() -> pd.DataFrame:
    """TweetEval sentiment (English tweets, 3 classes), balanced sample.

    The full set has ~60k tweets. A balanced sample of 2,500 per class keeps
    English from outweighing Urdu and Roman Urdu, the project's focus.
    """
    from datasets import concatenate_datasets, load_dataset

    ds = load_dataset("cardiffnlp/tweet_eval", "sentiment")
    names = ds["train"].features["label"].names  # ['negative', 'neutral', 'positive']
    df = concatenate_datasets([ds[split] for split in ds]).to_pandas()
    df = df.groupby("label", group_keys=False).sample(n=ENGLISH_PER_CLASS, random_state=42)
    return pd.DataFrame(
        {
            "text": df["text"].to_numpy(),
            "label": df["label"].map(lambda i: names[i]).to_numpy(),
            "source": "english_tweets",
        }
    )


SOURCES: dict[str, Callable[[], pd.DataFrame]] = {
    "roman_urdu_uci": _load_roman_urdu,
    "urdu_script": _load_urdu_script,
    "english_tweets": _load_english,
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
    """Label-stratified train/val/test split, done separately for each source.

    Splitting per source means adding a new dataset never changes which
    sentences of the existing sources land in the test set.
    """
    parts: dict[str, list[pd.DataFrame]] = {"train": [], "val": [], "test": []}
    for _, src in df.sort_values(["source", "text_norm"]).groupby("source"):
        train_val, test = train_test_split(
            src, test_size=test_size, stratify=src["label"], random_state=seed
        )
        train, val = train_test_split(
            train_val,
            test_size=val_size / (1 - test_size),
            stratify=train_val["label"],
            random_state=seed,
        )
        parts["train"].append(train)
        parts["val"].append(val)
        parts["test"].append(test)
    return {
        name: pd.concat(frames).sample(frac=1, random_state=seed).reset_index(drop=True)
        for name, frames in parts.items()
    }
