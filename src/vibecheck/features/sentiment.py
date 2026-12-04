"""Sentence sentiment, so a negative sentence ("not cozy at all") is never used as evidence.

uv run python -m vibecheck.features.sentiment [--force]    # sentence_sentiment.parquet (Task 14)
"""

from collections.abc import Callable

import pandas as pd


def build_sentiment(
    sentences: pd.DataFrame, classify: Callable[[list[str]], list[str]], batch_size: int = 64
) -> pd.DataFrame:
    """sentence_id and label (positive / neutral / negative) per sentence. Stub until Task 14."""
    return pd.DataFrame(columns=["sentence_id", "label"])


if __name__ == "__main__":
    print("build_sentiment is a stub until Task 14")
