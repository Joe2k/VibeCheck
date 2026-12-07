"""Sentence sentiment, so a negative sentence ("not cozy at all") is never used as evidence.

uv run python -m vibecheck.features.sentiment [--force]    # sentence_sentiment.parquet (Task 14)
"""

import functools
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from vibecheck.config import (
    MODELS,
    ROOT,
    SENTENCES_PATH,
    SENTIMENT_BATCH,
    SENTIMENT_LABELS,
    SENTIMENT_MAX_TOKENS,
    SENTIMENT_PATH,
)

Classify = Callable[[list[str]], list[str]]


@functools.cache
def load_classifier() -> Classify:
    """The real classifier: texts -> "positive" / "neutral" / "negative". Downloads ~500 MB the first time."""
    from transformers import pipeline  # slow to import, and tests never need it

    pipe = pipeline("sentiment-analysis", model=MODELS["sentiment"])

    def classify(texts: list[str]) -> list[str]:
        """One label per text, lowercased to match SENTIMENT_LABELS."""
        out = pipe(texts, batch_size=len(texts), truncation=True, max_length=SENTIMENT_MAX_TOKENS)
        return [r["label"].lower() for r in out]

    return classify


def build_sentiment(sentences: pd.DataFrame, classify: Classify, batch_size: int = 64) -> pd.DataFrame:
    """sentence_id and label (positive / neutral / negative) per sentence, in sentence_id order.

    Batches hold sentences of similar length (longest first), so little of each batch is padding.
    """
    if not np.array_equal(sentences["sentence_id"].to_numpy(), np.arange(len(sentences))):
        raise ValueError("sentences must be sorted by sentence_id, and the ids must be 0..n-1")
    texts = sentences["text"].tolist()
    order = np.argsort([-len(t) for t in texts], kind="stable")
    labels = np.empty(len(texts), dtype=object)
    for start in tqdm(range(0, len(texts), batch_size), desc="sentiment", unit="batch", disable=len(texts) < 10_000):
        ids = order[start : start + batch_size]
        got = classify([texts[i] for i in ids])
        if len(got) != len(ids) or not set(got) <= set(SENTIMENT_LABELS):
            raise ValueError(f"classify must return one of {SENTIMENT_LABELS} per text, got {got[:5]}...")
        labels[ids] = got
    return pd.DataFrame({"sentence_id": np.arange(len(texts)), "label": labels.astype(str)})


def save_sentiment(df: pd.DataFrame, path: Path) -> None:
    """to_parquet via a .part file, so a crash halfway never leaves a file that run_job would skip."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    df.to_parquet(partial, index=False)
    partial.replace(path)


def run_job(
    out_path: Path, force: bool = False, *, sentences_path: Path = SENTENCES_PATH, classify: Classify | None = None
) -> str:
    """Label every sentence and save to `out_path`, unless it already exists. Returns "built" or "skipped"."""
    if out_path.exists() and not force:
        print(f"{out_path.name} already exists (--force rebuilds it)")
        return "skipped"
    if not sentences_path.exists():
        raise FileNotFoundError(
            f"{sentences_path} is missing: copy it from the team Drive folder, or run `uv run poe build_sentences`"
        )
    sentences = pd.read_parquet(sentences_path, columns=["sentence_id", "text"])
    df = build_sentiment(sentences, classify or load_classifier(), batch_size=SENTIMENT_BATCH)
    save_sentiment(df, out_path)
    shown = out_path.relative_to(ROOT) if out_path.is_relative_to(ROOT) else out_path
    counts = df["label"].value_counts(normalize=True).round(3).to_dict()
    print(f"Saved {len(df):,} sentence labels to {shown}: {counts}")
    return "built"


if __name__ == "__main__":
    run_job(SENTIMENT_PATH, force="--force" in sys.argv)
