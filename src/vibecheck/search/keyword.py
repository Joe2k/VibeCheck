"""BM25 keyword search over sentence lemmas (S1).

uv run python -m vibecheck.search.keyword --build [--force]    # bm25_index.pkl
"""

from __future__ import annotations

import math
import pickle
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from vibecheck.config import BM25_B, BM25_K1, BM25_PATH, RETRIEVE_K, ROOT, SENTENCES_PATH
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
    """Build the BM25 index from `sentences["lemmas"]` (sentence_id 0..n-1)."""
    if not np.array_equal(sentences["sentence_id"].to_numpy(), np.arange(len(sentences))):
        raise ValueError("sentences must be sorted by sentence_id, and the ids must be 0..n-1")
    postings: dict[str, dict[int, int]] = {}
    lengths = np.zeros(len(sentences), dtype=np.int32)
    for sid, lemmas in zip(sentences["sentence_id"], sentences["lemmas"], strict=True):
        terms = lemmas.split()
        lengths[sid] = len(terms)
        for term, count in Counter(terms).items():
            postings.setdefault(term, {})[int(sid)] = count
    n = len(lengths)
    idf = {term: math.log((n - len(ids) + 0.5) / (len(ids) + 0.5) + 1) for term, ids in postings.items()}
    return Bm25Index(postings, lengths, idf, float(lengths.mean()) if n else 0.0)


def save_bm25(bm25: Bm25Index, path: Path) -> None:
    """Pickle the index's fields as a plain dict: a pickled dataclass made by `python -m` only loads from `__main__`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")  # a crash never leaves a file the CLI guard would skip
    with open(partial, "wb") as f:
        pickle.dump(vars(bm25), f, protocol=pickle.HIGHEST_PROTOCOL)
    partial.replace(path)


def load_bm25(path: Path) -> Bm25Index:
    """Read an index written by `save_bm25`."""
    with open(path, "rb") as f:
        return Bm25Index(**pickle.load(f))


def keyword_search(
    index: SearchIndex, text: str, k: int = RETRIEVE_K, mask: np.ndarray | None = None
) -> list[tuple[int, float]]:
    """Top `k` (sentence_id, BM25 score), best first, ties by sentence_id; masked-out ids never count."""
    bm25 = index.bm25
    if bm25 is None:
        raise ValueError("this index has no BM25: run `uv run poe build_bm25`, which calls build_bm25()")
    if len(bm25.lengths) != len(index.sentences):
        raise ValueError(
            f"the BM25 index has {len(bm25.lengths)} sentences but the sentence table has {len(index.sentences)}: "
            "rebuild it with `uv run python -m vibecheck.search.keyword --build --force`"
        )
    if mask is not None and np.asarray(mask).dtype != bool:
        raise ValueError(f"mask must be a bool array, got {np.asarray(mask).dtype}")
    if mask is not None and len(mask) != len(bm25.lengths):
        raise ValueError(f"mask has {len(mask)} entries, expected one per sentence ({len(bm25.lengths)})")
    if k <= 0:
        return []
    scores = np.zeros(len(bm25.lengths))
    for term in lemmatize([text])[0].split():  # a repeated query word counts again, as in rank_bm25
        if term not in bm25.postings:
            continue
        ids = np.fromiter(bm25.postings[term].keys(), dtype=np.int64)
        tf = np.fromiter(bm25.postings[term].values(), dtype=np.float64)
        norm = BM25_K1 * (1 - BM25_B + BM25_B * bm25.lengths[ids] / bm25.avg_len)
        scores[ids] += bm25.idf[term] * tf * (BM25_K1 + 1) / (tf + norm)
    keep = scores > 0 if mask is None else (scores > 0) & mask
    ids = np.flatnonzero(keep)
    ids = ids[np.lexsort((ids, -scores[ids]))][:k]  # best first; ties by sentence_id
    return [(int(i), float(scores[i])) for i in ids]


if __name__ == "__main__":
    if BM25_PATH.exists() and "--force" not in sys.argv:
        print(f"{BM25_PATH.relative_to(ROOT)} already exists (--force rebuilds)")
        sys.exit()
    save_bm25(build_bm25(pd.read_parquet(SENTENCES_PATH, columns=["sentence_id", "lemmas"])), BM25_PATH)
    print(f"Saved BM25 index to {BM25_PATH.relative_to(ROOT)}")
