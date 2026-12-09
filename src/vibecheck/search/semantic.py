"""Meaning search (S2): cosine between the query and every sentence embedding."""

import numpy as np
import torch

from vibecheck.config import RETRIEVE_K, SEMANTIC_CHUNK
from vibecheck.search.index import SearchIndex


def semantic_search(
    index: SearchIndex, text: str, k: int = RETRIEVE_K, mask: np.ndarray | None = None
) -> list[tuple[int, float]]:
    """Top `k` (sentence_id, cosine), best first, only where `mask` is True. Ties go to the lower sentence_id."""
    ids = np.arange(len(index.embeddings)) if mask is None else np.flatnonzero(mask)
    if not text.strip() or k <= 0 or len(ids) == 0:
        return []
    query = torch.from_numpy(np.asarray(index.encoder.encode([text], normalize_embeddings=True)[0], dtype=np.float32))
    emb, rows = torch.from_numpy(index.embeddings), torch.from_numpy(ids)
    scores = np.empty(len(ids), dtype=np.float32)
    # torch, not numpy: numpy's float16 -> float32 cast alone takes ~1.3 s for 580k rows, torch's whole search ~0.25 s.
    # In chunks, so the float32 copy stays ~200 MB instead of ~1.8 GB.
    for start in range(0, len(ids), SEMANTIC_CHUNK):
        chunk = emb.index_select(0, rows[start : start + SEMANTIC_CHUNK]).float()
        scores[start : start + len(chunk)] = (chunk @ query).numpy()
    top = min(k, len(ids))
    if top < len(ids):
        # Keep every row tied with the top-th score, so the lexsort below (not argpartition) decides who gets cut.
        cutoff = -np.partition(-scores, top - 1)[top - 1]
        best = np.flatnonzero(scores >= cutoff)
    else:
        best = np.arange(len(ids))
    best = best[np.lexsort((ids[best], -scores[best]))][:top]
    return [(int(ids[i]), float(scores[i])) for i in best]
