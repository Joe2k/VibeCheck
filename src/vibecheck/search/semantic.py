"""Meaning search (S2): cosine between the query and every sentence embedding."""

import numpy as np

from vibecheck.config import RETRIEVE_K
from vibecheck.search.index import SearchIndex


def semantic_search(
    index: SearchIndex, text: str, k: int = RETRIEVE_K, mask: np.ndarray | None = None
) -> list[tuple[int, float]]:
    """Top `k` (sentence_id, cosine), best first, only where `mask` is True. Stub until Task 16."""
    return []
