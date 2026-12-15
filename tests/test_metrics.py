import pandas as pd
import pytest

from raaye.metrics import score


def test_score_overall_and_by_source():
    df = pd.DataFrame(
        {
            "label": ["positive", "negative", "neutral", "positive"],
            "source": ["a", "a", "a", "b"],
        }
    )
    result = score(df, ["positive", "negative", "positive", "negative"])
    assert result["accuracy"] == pytest.approx(0.5)
    assert result["by_source"]["a"]["rows"] == 3
    assert result["by_source"]["a"]["accuracy"] == pytest.approx(2 / 3)
    assert result["by_source"]["b"]["accuracy"] == 0.0
    # rows = true label, columns = predicted (negative, neutral, positive)
    assert result["confusion_matrix"]["matrix"] == [[1, 0, 0], [0, 0, 1], [1, 0, 1]]
