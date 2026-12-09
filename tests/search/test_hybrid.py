import dataclasses

import numpy as np
import pytest

from vibecheck.schema import SlangHit
from vibecheck.search.hybrid import candidate_mask, place_scores, review_contexts, rrf_merge, search
from vibecheck.search.semantic import semantic_search


def test_mask_keeps_type_and_drops_negatives(index):
    m = candidate_mask(index, "bar")
    assert np.flatnonzero(m).tolist() == [12, 13, 14, 15]
    assert not candidate_mask(index, None)[[1, 11]].any()


def test_rrf_rewards_agreement():
    s = rrf_merge([[(10, 9.0), (11, 1.0)], [(11, 0.9)]])
    assert s[11] == pytest.approx(1 / 62 + 1 / 61) and s[11] > s[10]


def test_rrf_of_nothing_is_empty():
    assert rrf_merge([]) == {} and rrf_merge([[], []]) == {}


def test_place_score_is_sum_of_top_3(index):
    out = place_scores(index, {6: 0.5, 7: 0.4, 8: 0.3, 9: 0.9})
    assert out[0] == ("p_fancy", pytest.approx(1.2), (6, 7, 8))


def test_place_score_ties_go_to_gmap_id(index):
    assert [g for g, _, _ in place_scores(index, {9: 0.5, 6: 0.5})] == ["p_fancy", "p_taco"]


def test_semantic_search_is_cosine_best_first(index):
    out = semantic_search(index, "cozy comfy couches")
    assert out[0][0] == 0 and out[0][1] == pytest.approx(1.0, abs=1e-2)
    assert [score for _, score in out] == sorted((score for _, score in out), reverse=True)


def test_semantic_search_respects_mask_and_k(index):
    mask = np.zeros(16, dtype=bool)
    mask[[3, 4, 5]] = True
    out = semantic_search(index, "quiet study", k=2, mask=mask)
    assert len(out) == 2 and {sid for sid, _ in out} <= {3, 4, 5}
    assert semantic_search(index, "quiet study", k=50, mask=mask)[-1][0] in {3, 4, 5}
    assert semantic_search(index, "quiet", mask=np.zeros(16, dtype=bool)) == []
    assert semantic_search(index, "quiet", k=0) == [] and semantic_search(index, "  ") == []


def test_semantic_search_ties_at_the_cutoff_go_to_lower_ids(index):
    # Rows 0-2 and 9-15 share the best embedding. On this layout argpartition alone keeps a higher id than 9 for k=4.
    best = np.isin(np.arange(16), [0, 1, 2, *range(9, 16)])
    tied = dataclasses.replace(index, embeddings=np.where(best[:, None], index.embeddings[0], index.embeddings[3]))
    assert [sid for sid, _ in semantic_search(tied, "cozy comfy couches", k=4)] == [0, 1, 2, 9]
    assert [sid for sid, _ in semantic_search(tied, "cozy comfy couches", k=11)] == [0, 1, 2, *range(9, 16), 3]


def test_semantic_search_in_chunks_matches_one_pass(index, monkeypatch):
    whole = semantic_search(index, "fancy dinner")
    monkeypatch.setattr("vibecheck.search.semantic.SEMANTIC_CHUNK", 3)
    assert semantic_search(index, "fancy dinner") == whole


def test_cafe_query_returns_only_cafes_without_negative_evidence(index):
    res = search(index, "cozy cafe", "S3")
    assert res[0].gmap_id == "p_cozy" and {r.gmap_id for r in res} <= {"p_cozy", "p_study"}
    assert all(1 not in r.evidence for r in res)


def test_expansion_helps_slang(index):
    assert search(index, "boujee dinner spot", "S4")[0].gmap_id == "p_fancy"


def test_s4_results_carry_the_slang_hits(index):
    res = search(index, "boujee dinner spot", "S4")
    assert [h.term for h in res[0].slang] == ["boujee"]
    assert all(r.slang == () for r in search(index, "boujee dinner spot", "S3"))


def test_few_places_and_empty_queries(index):
    assert len(search(index, "loud bar", "S1")) <= 2
    assert search(index, "", "S3") == [] and search(index, "!!!", "S4") == []


def test_no_slang_no_type_means_s4_equals_s3(index):
    def ids(system):
        return [r.gmap_id for r in search(index, "good tacos", system)]

    assert ids("S4") == ids("S3")


@pytest.mark.parametrize("system", ["S1", "S2", "S3", "S4", "S5", "S6"])
def test_every_system_returns_at_most_k_scored_places(index, system):
    res = search(index, "quiet place to study", system, k=2)
    assert 1 <= len(res) <= 2 and res[0].gmap_id == "p_study"
    assert [r.score for r in res] == sorted((r.score for r in res), reverse=True)
    assert all(1 <= len(r.evidence) <= 3 for r in res)


def test_review_contexts_are_the_sentences_using_the_word_closest_to_the_query(index):
    ctx = review_contexts(index, "taco", "delicious tacos", n=1)  # "taco" also finds "tacos"
    rows = index.sentences.index[index.sentences["text"] == "The tacos are delicious."]
    assert ctx.shape == (1, index.embeddings.shape[1])
    assert np.allclose(ctx[0], index.embeddings[rows[0]], atol=1e-3)
    assert review_contexts(index, "zzzz", "delicious tacos") is None


def test_review_contexts_rank_by_the_query_without_the_term(index):
    # The encoder doesn't know slang, so the term itself would pull in its plain uses ("lit" -> lighting).
    seen = []

    class Spy:
        def encode(self, texts, normalize_embeddings=True):
            seen.extend(texts)
            return index.encoder.encode(texts, normalize_embeddings)

    spied = dataclasses.replace(index, encoder=Spy())
    review_contexts(spied, "taco", "delicious Tacos")
    review_contexts(spied, "taco", "tacos")  # nothing left: rank by the query as is
    assert seen == ["delicious", "tacos"]


def test_s4_weighs_an_everyday_word_by_review_context(index):
    # The fake encoder knows few concepts, so the plain sense is one it can place: makeup.
    lexicon = {"packed": [("Popular and lively.", "wiktionary"), ("Covered in makeup.", "literal")]}
    world = dataclasses.replace(index, lexicon=lexicon, common_words=index.common_words | {"packed"})
    # Fake reviews use "packed" for crowds ("Tasty food, packed at lunch."), so the slang sense wins.
    assert search(world, "packed taco spot", "S4")[0].slang == (
        SlangHit("packed", "Popular and lively.", "wiktionary"),
    )
