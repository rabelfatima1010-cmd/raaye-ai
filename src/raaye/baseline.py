"""Classical baselines that the fine-tuned transformer has to beat."""

from __future__ import annotations

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from raaye.metrics import score


def _features() -> FeatureUnion:
    # Word n-grams catch phrases ("bohat acha"); character n-grams catch
    # spelling variants the normalizer missed and work for Urdu script too.
    return FeatureUnion(
        [
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b|<\w+>")),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=200_000)),
        ]
    )


def build_model(kind: str, C: float = 1.0) -> Pipeline:
    if kind == "majority":
        clf = DummyClassifier(strategy="most_frequent")
        return Pipeline([("clf", clf)])
    if kind == "logreg":
        # scikit-learn 1.10 renamed C to alpha (= 1 / C); support both.
        if "alpha" in LogisticRegression().get_params():
            clf = LogisticRegression(alpha=1.0 / C, max_iter=2000, class_weight="balanced")
        else:
            clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
    elif kind == "linear_svm":
        clf = LinearSVC(C=C, class_weight="balanced")
    else:
        raise ValueError(f"unknown model kind: {kind}")
    return Pipeline([("features", _features()), ("clf", clf)])


def evaluate(model: Pipeline, df: pd.DataFrame, text_col: str = "text_norm") -> dict:
    """Overall, per-class and per-source metrics on one split."""
    return score(df, model.predict(df[text_col]))
