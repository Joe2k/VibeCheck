import pandas as pd

from vibecheck.evaluation import metrics
from vibecheck.evaluation.metrics import RUN_COLUMNS, pool_pairs, run_systems
from vibecheck.schema import Result


def test_runs_have_one_row_per_result(index, test_set):
    runs = run_systems(index, test_set, ["S1", "S3"])
    assert list(runs.columns) == ["query_id", "system", "rank", "gmap_id", "score"]
    assert runs.groupby(["query_id", "system"])["rank"].min().eq(1).all()


def test_runs_copy_results_in_rank_order(index, test_set, monkeypatch):
    calls = []

    def fake_search(idx, query, system, *args, **kwargs):
        calls.append((query, system))
        return [Result(f"{system}-{n}", 1.0 / n, (), ()) for n in range(1, 4)]

    monkeypatch.setattr(metrics, "search", fake_search)
    runs = run_systems(index, test_set, ["S1", "S3"])
    assert list(runs.columns) == RUN_COLUMNS
    assert len(runs) == len(test_set) * 2 * 3
    assert sorted(calls) == sorted((text, s) for text in test_set["text"] for s in ["S1", "S3"])
    first = runs[(runs["query_id"] == test_set["query_id"].iloc[0]) & (runs["system"] == "S3")]
    assert first["rank"].tolist() == [1, 2, 3]
    assert first["gmap_id"].tolist() == ["S3-1", "S3-2", "S3-3"]
    assert first["score"].tolist() == [1.0, 0.5, 1.0 / 3]


def test_pool_pairs_dedupes_across_systems():
    runs = pd.DataFrame(
        {
            "query_id": ["q1"] * 3,
            "system": ["S1", "S3", "S3"],
            "rank": [1, 1, 2],
            "gmap_id": ["a", "a", "b"],
            "score": [1.0, 1.0, 0.5],
        }
    )
    assert pool_pairs(runs).values.tolist() == [["q1", "a"], ["q1", "b"]]


def test_pool_pairs_of_no_runs_keeps_columns():
    assert list(pool_pairs(pd.DataFrame(columns=RUN_COLUMNS)).columns) == ["query_id", "gmap_id"]
