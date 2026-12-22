import pandas as pd

from raaye.data import clean, split


def _frame(source: str, n: int) -> pd.DataFrame:
    labels = ["negative", "neutral", "positive"]
    return pd.DataFrame(
        {
            "text": [f"{source} sentence number {i}" for i in range(n)],
            "label": [labels[i % 3] for i in range(n)],
            "source": source,
        }
    )


def test_clean_drops_duplicates_and_conflicting_labels():
    df = pd.DataFrame(
        {
            "text": ["acha hai", "acha hai", "bura hai", "Bura hai", "ok"],
            "label": ["positive", "positive", "negative", "positive", "neutral"],
            "source": "s",
        }
    )
    cleaned, report = clean(df)
    assert cleaned["text_norm"].tolist() == ["acha hai"]
    assert report.exact_duplicates == 1
    assert report.conflicting_labels == 2  # "bura hai" seen as both labels
    assert report.empty_or_short == 1  # "ok" is under 3 characters


def test_adding_a_source_does_not_change_existing_test_rows():
    a, _ = clean(_frame("a", 300))
    b, _ = clean(_frame("b", 300))
    before = split(a)["test"]
    after = split(pd.concat([a, b], ignore_index=True))["test"]
    assert set(before["text"]) == set(after.loc[after["source"] == "a", "text"])


def test_split_sizes_and_no_overlap():
    df, _ = clean(_frame("a", 1000))
    parts = split(df)
    assert [len(parts[k]) for k in ("train", "val", "test")] == [800, 100, 100]
    seen = [set(parts[k]["text"]) for k in ("train", "val", "test")]
    assert not (seen[0] & seen[1] or seen[0] & seen[2] or seen[1] & seen[2])
