"""One search, start to finish: mask, retrieve, merge with RRF, score places."""

import numpy as np

from vibecheck.config import EVIDENCE_N, RRF_C, TOP_K
from vibecheck.schema import Result
from vibecheck.search.index import SearchIndex


def candidate_mask(index: SearchIndex, place_type: str | None) -> np.ndarray:
    """True for sentences of the right place type that aren't negative. Stub until Task 16: all True."""
    return np.ones(len(index.sentences), dtype=bool)


def rrf_merge(lists: list[list[tuple[int, float]]], c: int = RRF_C) -> dict[int, float]:
    """Reciprocal rank fusion: sentence_id -> sum of 1 / (c + rank). Stub until Task 16."""
    return {}


def place_scores(
    index: SearchIndex, scores: dict[int, float], n: int = EVIDENCE_N
) -> list[tuple[str, float, tuple[int, ...]]]:
    """(gmap_id, sum of its best `n` sentence scores, those sentence ids), best first. Stub until Task 16."""
    return []


def search(index: SearchIndex, query: str, system: str, k: int = TOP_K) -> list[Result]:
    """Top `k` places for `query` under one of SYSTEMS. Stub until Task 16."""
    return []
