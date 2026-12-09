import numpy as np
import pytest

from vibecheck.search import rerank as rerank_module
from vibecheck.search.hybrid import search
from vibecheck.search.rerank import rerank
from vibecheck.testing import TEST_SET, FakeCrossEncoder

QUERIES = [*TEST_SET["text"], "good tacos", "fancy lounge", "lowkey spot to grind"]


@pytest.mark.parametrize("query", QUERIES)
def test_s6_returns_the_same_places_as_s4(index, query):
    s4, s6 = search(index, query, "S4", k=50), search(index, query, "S6", k=50)
    assert sorted(r.gmap_id for r in s6) == sorted(r.gmap_id for r in s4)
    assert [r.slang for r in s6] == [s4[0].slang] * len(s6)


def test_s6_keeps_each_places_evidence_and_sorts_it(index):
    s4 = {r.gmap_id: r.evidence for r in search(index, "boujee dinner spot", "S4")}
    for r in search(index, "boujee dinner spot", "S6"):
        assert sorted(r.evidence) == sorted(s4[r.gmap_id])
    assert search(index, "cozy cafe", "S6")[0].evidence[0] == 0  # "Super cozy spot with comfy couches."


def test_s6_reranks_with_the_search_as_typed(index, monkeypatch):
    # The cross-encoder reads the user's words; the appended dictionary words confused it.
    seen = []

    class Spy(FakeCrossEncoder):
        def predict(self, pairs, batch_size=32):
            seen.extend(q for q, _ in pairs)
            return super().predict(pairs, batch_size)

    monkeypatch.setattr(rerank_module, "load_reranker", Spy)
    assert search(index, "boujee dinner spot", "S6") and set(seen) == {"boujee dinner spot"}


def test_rerank_blends_retrieval_and_cross_encoder_ranks(index):
    class Fixed:  # cross-encoder order: d, a, b, c
        def predict(self, pairs, batch_size=32):
            return np.array([{9: 0.8, 6: 0.5, 13: 0.4, 1: 0.9}[sid] for sid in sids(pairs)])

    def sids(pairs):
        texts = index.sentences["text"].tolist()
        return [texts.index(t) for _, t in pairs]

    ranked = [("a", 4.0, (9,)), ("b", 3.0, (6,)), ("c", 2.0, (13,)), ("d", 1.0, (1,))]
    out = rerank(index, "q", ranked, reranker=Fixed())
    # d moves up from 4th but not past a, which both rankings like: score = 1/(60 + rank) summed over both.
    assert [g for g, _, _ in out] == ["a", "d", "b", "c"]
    assert out[0][1] == pytest.approx(1 / 61 + 1 / 62)
    assert [s for _, s, _ in out] == sorted((s for _, s, _ in out), reverse=True)


def test_rerank_can_reorder(index):
    ranked = [("p_taco", 2.0, (9, 10)), ("p_fancy", 1.0, (6, 7))]
    assert [g for g, _, _ in rerank(index, "fancy upscale", ranked, reranker=FakeCrossEncoder())] == [
        "p_fancy",
        "p_taco",
    ]


def test_rerank_keeps_only_the_top_n_and_handles_nothing(index):
    ranked = [("p_taco", 2.0, (9,)), ("p_fancy", 1.0, (6,))]
    assert [g for g, _, _ in rerank(index, "fancy", ranked, n=1, reranker=FakeCrossEncoder())] == ["p_taco"]
    assert rerank(index, "fancy", [], reranker=FakeCrossEncoder()) == []


def test_rerank_ties_go_to_gmap_id(index):
    class Constant:
        def predict(self, pairs, batch_size=32):
            return np.full(len(pairs), 0.5)

    ranked = [("p_taco", 2.0, (11, 9)), ("p_dive", 1.0, (13, 12))]
    out = rerank(index, "loud", ranked, reranker=Constant())
    both = pytest.approx(1 / 61 + 1 / 62)
    assert out == [("p_dive", both, (12, 13)), ("p_taco", both, (9, 11))]  # evidence ties go to the lower id


def test_s6_empty_query_is_empty(index):
    assert search(index, "", "S6") == [] and search(index, "?!", "S6") == []
