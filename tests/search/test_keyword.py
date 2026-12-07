import math
import pickle

import numpy as np
from rank_bm25 import BM25Okapi

from vibecheck.config import BM25_B, BM25_K1
from vibecheck.data.sentences import lemmatize
from vibecheck.search.keyword import build_bm25, keyword_search, load_bm25, save_bm25


def test_quiet_study_finds_the_study_cafe(index):
    assert keyword_search(index, "quiet study")[0][0] == 3


def test_mask_is_applied_before_top_k(index):
    mask = ~index.sentences["gmap_id"].eq("p_study").to_numpy()
    ids = [sid for sid, _ in keyword_search(index, "quiet study", mask=mask, k=1)]
    assert ids == [15]


def test_matches_rank_bm25_top_result(index):
    for q in ["cozy couches", "fancy dinner", "loud music"]:
        ours = keyword_search(index, q)[0][0]
        ref = BM25Okapi([s.split() for s in index.sentences["lemmas"]]).get_scores(lemmatize([q])[0].split()).argmax()
        assert ours == ref


def test_unknown_or_empty_query_returns_nothing(index):
    assert keyword_search(index, "zzzz") == [] and keyword_search(index, "") == []


def test_score_is_bm25_okapi(index):
    docs = [s.split() for s in index.sentences["lemmas"]]
    n, avg = len(docs), sum(map(len, docs)) / len(docs)

    def expected(sid: int, terms: list[str]) -> float:
        total = 0.0
        for t in terms:
            df, tf = sum(t in d for d in docs), docs[sid].count(t)
            idf = math.log((n - df + 0.5) / (df + 0.5) + 1)
            total += idf * tf * (BM25_K1 + 1) / (tf + BM25_K1 * (1 - BM25_B + BM25_B * len(docs[sid]) / avg))
        return total

    for sid, score in keyword_search(index, "quiet cozy study"):
        assert math.isclose(score, expected(sid, ["quiet", "cozy", "study"]))


def test_results_are_best_first_with_ties_by_id_and_capped_at_k(index):
    results = keyword_search(index, "fancy quiet cozy loud tasty")
    scores = [s for _, s in results]
    assert scores == sorted(scores, reverse=True) and all(s > 0 for s in scores)
    assert all(a[0] < b[0] for a, b in zip(results, results[1:], strict=False) if a[1] == b[1])
    assert len(keyword_search(index, "fancy quiet cozy loud tasty", k=2)) == 2


def test_build_bm25_counts_terms_and_lengths(index):
    bm25 = build_bm25(index.sentences)
    assert bm25.postings["cozy"] == {0: 1, 1: 1}
    assert bm25.lengths.tolist() == [len(s.split()) for s in index.sentences["lemmas"]]
    assert np.isclose(bm25.avg_len, bm25.lengths.mean())
    assert bm25.idf["music"] > bm25.idf["loud"]  # rarer lemma, higher idf


def test_saved_index_is_plain_data_so_any_script_can_load_it(index, tmp_path):
    # Pickling the dataclass from `python -m ...` records `__main__.Bm25Index`, which nothing else can load.
    save_bm25(index.bm25, tmp_path / "bm25.pkl")
    with open(tmp_path / "bm25.pkl", "rb") as f:
        assert type(pickle.load(f)) is dict
    back = load_bm25(tmp_path / "bm25.pkl")
    assert back.postings == index.bm25.postings and back.lengths.tolist() == index.bm25.lengths.tolist()
