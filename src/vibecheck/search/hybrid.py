"""One search, start to finish: mask, retrieve, merge with RRF, score places, rerank (S6 only)."""

import functools
import re

import numpy as np

from vibecheck.config import CONTEXT_SENTENCES, EVIDENCE_N, RETRIEVE_K, RRF_C, TOP_K
from vibecheck.schema import Result
from vibecheck.search.index import SearchIndex
from vibecheck.search.keyword import keyword_search
from vibecheck.search.rerank import rerank
from vibecheck.search.semantic import semantic_search
from vibecheck.search.systems import SYSTEMS
from vibecheck.slang.expand import _plural_pattern, detect_place_type, expand, words
from vibecheck.slang.rewrite import rewrite

RETRIEVERS = {"bm25": keyword_search, "dense": semantic_search}
HAS_WORD = re.compile(r"[^\W_]")  # a letter or digit


@functools.lru_cache(maxsize=4)
def sentence_groups(index: SearchIndex) -> tuple[np.ndarray, np.ndarray]:
    """Each sentence's place group, and whether it isn't negative. Computed once per index."""
    groups = index.sentences["gmap_id"].map(index.places["group"]).to_numpy()
    return groups, (index.sentences["label"] != "negative").to_numpy()


def candidate_mask(index: SearchIndex, place_type: str | None) -> np.ndarray:
    """True for sentences of the right place type (any type if None) that aren't negative."""
    groups, not_negative = sentence_groups(index)
    return not_negative if place_type is None else not_negative & (groups == place_type)


@functools.lru_cache(maxsize=4096)
def _sentences_with(index: SearchIndex, term: str) -> np.ndarray:
    """Ids of the sentences that use `term` or its plural. Cached: a scan of every sentence takes ~0.3 s."""
    return np.flatnonzero(index.sentences["text"].str.contains(_plural_pattern([term])).to_numpy())


def review_contexts(index: SearchIndex, term: str, query: str, n: int = CONTEXT_SENTENCES) -> np.ndarray | None:
    """Embeddings of the `n` review sentences that use `term` and read most like the rest of `query`, or None if
    none do.

    These are how reviewers use the word in a context like the search's: "lit" next to "bar" in "the bar was
    lit", "dog" next to "friendly" in "dog friendly patio". expand() picks the sense that fits them best. The term
    itself is left out of the ranking: the encoder doesn't know slang, so "lit" would pull in sentences on lighting.
    """
    rows = _sentences_with(index, term)
    if not len(rows):
        return None
    pattern = _plural_pattern(term.split())
    rest = " ".join(w for w in words(query) if not pattern.fullmatch(w)) or query
    vecs = index.embeddings[rows].astype(np.float32)  # already unit length
    q = np.asarray(index.encoder.encode([rest], normalize_embeddings=True)[0], dtype=np.float32)
    return vecs[np.argsort(-(vecs @ q), kind="stable")[:n]]


def rrf_merge(lists: list[list[tuple[int, float]]], c: int = RRF_C) -> dict[int, float]:
    """Reciprocal rank fusion: sentence_id -> sum of 1 / (c + rank), rank starting at 1."""
    merged: dict[int, float] = {}
    for ranked in lists:
        for rank, (sentence_id, _) in enumerate(ranked, start=1):
            merged[sentence_id] = merged.get(sentence_id, 0.0) + 1 / (c + rank)
    return merged


def place_scores(
    index: SearchIndex, scores: dict[int, float], n: int = EVIDENCE_N
) -> list[tuple[str, float, tuple[int, ...]]]:
    """(gmap_id, sum of its best `n` sentence scores, those sentence ids), best first; ties by gmap_id."""
    by_place: dict[str, list[tuple[float, int]]] = {}
    gmap_ids = index.sentences["gmap_id"].to_numpy()
    for sentence_id, score in scores.items():
        by_place.setdefault(gmap_ids[sentence_id], []).append((score, sentence_id))
    out = []
    for gmap_id, found in by_place.items():
        best = sorted(found, key=lambda pair: (-pair[0], pair[1]))[:n]
        out.append((gmap_id, sum(score for score, _ in best), tuple(sid for _, sid in best)))
    return sorted(out, key=lambda row: (-row[1], row[0]))


def search(index: SearchIndex, query: str, system: str, k: int = TOP_K) -> list[Result]:
    """Top `k` places for `query` under one of SYSTEMS. A query with no letter or digit returns []."""
    if not HAS_WORD.search(query):
        return []
    config, slang = SYSTEMS[system], ()
    if config.query == "expanded":
        contexts = functools.partial(review_contexts, index, query=query)
        expansion = expand(index.lexicon, index.encoder, query, index.common_words, contexts)
        text, slang = expansion.expanded_text, expansion.hits
    else:
        text = rewrite(query) if config.query == "rewritten" else query
    mask = candidate_mask(index, detect_place_type(query))
    lists = [RETRIEVERS[name](index, text, k=RETRIEVE_K, mask=mask) for name in config.retrievers]
    ranked = place_scores(index, rrf_merge(lists))
    if config.rerank:
        ranked = rerank(index, query, ranked)  # the cross-encoder reads the search as typed
    return [Result(gmap_id, score, evidence, slang) for gmap_id, score, evidence in ranked[:k]]
