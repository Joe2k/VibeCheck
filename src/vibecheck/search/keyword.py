"""Keyword search over sentence lemmas (S1). BM25 arrives in Task 6.

uv run python -m vibecheck.search.keyword --build    # bm25_index.pkl (Task 6)
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from vibecheck.config import RETRIEVE_K
from vibecheck.data.sentences import lemmatize

if TYPE_CHECKING:
    from vibecheck.search.index import SearchIndex


@dataclass(frozen=True)
class Bm25Index:
    """Inverted index: lemma -> {sentence_id: count}, plus what BM25 needs to score."""

    postings: dict[str, dict[int, int]]
    lengths: np.ndarray
    idf: dict[str, float]
    avg_len: float


def build_bm25(sentences: pd.DataFrame) -> Bm25Index:
    """Build the BM25 index from `sentences["lemmas"]`. Stub until Task 6: empty."""
    return Bm25Index(postings={}, lengths=np.zeros(0, dtype=np.int32), idf={}, avg_len=0.0)


def save_bm25(bm25: Bm25Index, path: Path) -> None:
    """Pickle the index to `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(bm25, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_bm25(path: Path) -> Bm25Index:
    """Read an index written by `save_bm25`."""
    with open(path, "rb") as f:
        return pickle.load(f)


def keyword_search(
    index: SearchIndex, text: str, k: int = RETRIEVE_K, mask: np.ndarray | None = None
) -> list[tuple[int, float]]:
    """Top `k` (sentence_id, score), best first, no zero scores. Stub until Task 6: score = shared lemmas."""
    query = set(lemmatize([text])[0].split())
    if not query:
        return []
    scores = np.array([len(query & set(lemmas.split())) for lemmas in index.sentences["lemmas"]], dtype=float)
    keep = scores > 0 if mask is None else (scores > 0) & mask
    ids = np.flatnonzero(keep)
    ids = ids[np.lexsort((ids, -scores[ids]))][:k]  # best first; ties by sentence_id
    return [(int(i), float(scores[i])) for i in ids]


if __name__ == "__main__":
    print("build_bm25 is a stub until Task 6")
