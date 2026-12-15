"""The label schema shared by every dataset and model in the project."""

SENTIMENT_LABELS = ["negative", "neutral", "positive"]
LABEL2ID = {label: i for i, label in enumerate(SENTIMENT_LABELS)}
ID2LABEL = dict(enumerate(SENTIMENT_LABELS))
