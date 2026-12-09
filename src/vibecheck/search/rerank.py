"""S6: a cross-encoder rescores S4's top places from their evidence sentences, blended with S4's ranking."""

import functools
from typing import Any

from vibecheck.config import MODELS, RERANK_BATCH, RERANK_N, RRF_C
from vibecheck.search.index import SearchIndex

# A CrossEncoder, or FakeCrossEncoder in tests: .predict([(query, sentence), ...], batch_size=...) -> scores in [0, 1].
Reranker = Any
Ranked = list[tuple[str, float, tuple[int, ...]]]  # (gmap_id, score, evidence sentence ids), best first


@functools.cache
def load_reranker() -> Reranker:
    """The real cross-encoder, with a sigmoid so scores are in [0, 1]. Downloads ~90 MB the first time."""
    import torch
    from sentence_transformers import CrossEncoder  # slow to import, and tests never need it

    return CrossEncoder(MODELS["reranker"], activation_fn=torch.nn.Sigmoid())


def rerank(index: SearchIndex, text: str, ranked: Ranked, n: int = RERANK_N, reranker: Reranker = None) -> Ranked:
    """Rerank the top `n` places by blending two rankings with RRF: the one given, and the cross-encoder's (the sum
    of its scores for `text` against each place's evidence). score = 1/(RRF_C + rank) + 1/(RRF_C + cross rank).

    Used alone the cross-encoder threw away what retrieval knew (it doesn't know slang either), so it only moves
    places the two agree on. Evidence is re-sorted by cross-encoder score, best first. Places after the top `n`
    are dropped. Ties go to gmap_id.
    """
    top = ranked[:n]
    if not top:
        return []
    reranker = reranker if reranker is not None else load_reranker()
    texts = index.sentences["text"].to_numpy()
    pairs = [(text, texts[sid]) for _, _, evidence in top for sid in evidence]
    scores = iter(float(s) for s in reranker.predict(pairs, batch_size=RERANK_BATCH))
    crossed = []
    for gmap_id, _, evidence in top:
        scored = sorted(((next(scores), sid) for sid in evidence), key=lambda pair: (-pair[0], pair[1]))
        crossed.append((gmap_id, sum(score for score, _ in scored), tuple(sid for _, sid in scored)))
    cross_rank = {g: r for r, (g, _, _) in enumerate(sorted(crossed, key=lambda row: (-row[1], row[0])), start=1)}
    out = [
        (gmap_id, 1 / (RRF_C + rank) + 1 / (RRF_C + cross_rank[gmap_id]), evidence)
        for rank, (gmap_id, _, evidence) in enumerate(crossed, start=1)
    ]
    return sorted(out, key=lambda row: (-row[1], row[0]))
