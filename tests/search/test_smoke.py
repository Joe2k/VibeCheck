import numpy as np

from vibecheck.config import SMOKE_QUERIES
from vibecheck.search import smoke as smoke_module
from vibecheck.search.smoke import failures, main, smoke
from vibecheck.search.systems import SYSTEMS


def test_smoke_covers_every_system(index):
    out = smoke(index)
    assert len(out) == 3 * len(SYSTEMS) and set(out["system"]) == set(SYSTEMS)


def test_smoke_rows_are_queries_by_systems(index):
    out = smoke(index)
    assert list(out.columns) == ["query", "system", "n_results", "top_gmap_id"]
    assert out["query"].tolist() == [q for q in SMOKE_QUERIES for _ in SYSTEMS]
    cafe = out[out["query"] == "cozy cafe"]
    assert (cafe["n_results"] > 0).all() and set(cafe["top_gmap_id"]) <= {"p_cozy", "p_study"}


def test_s5_falls_back_to_the_original_query_offline(index):
    out = smoke(index, ["cozy cafe"]).set_index("system")
    assert out.loc["S5", "top_gmap_id"] == out.loc["S3", "top_gmap_id"]


def test_main_passes_on_the_fixture_world(index, capsys):
    assert main(index) == 0
    printed = capsys.readouterr().out
    assert "Cozy Corner Cafe" in printed and printed.rstrip().endswith("OK")


def test_main_fails_when_a_system_finds_no_cafe(index, monkeypatch, capsys):
    real = smoke_module.search

    def no_dense_cafes(index, query, system, k=10):
        return [] if (system == "S2" and query == "cozy cafe") else real(index, query, system, k)

    monkeypatch.setattr(smoke_module, "search", no_dense_cafes)
    assert main(index) == 1
    assert "FAIL: S2" in capsys.readouterr().out


def test_no_results_for_other_queries_is_not_a_failure(index):
    index.sentences.loc[np.arange(12, 16), "label"] = "negative"  # every bar sentence
    from vibecheck.search import hybrid

    hybrid.sentence_groups.cache_clear()
    out = smoke(index)
    assert (out.loc[out["query"] == "loud bar", "n_results"] == 0).all() and failures(out) == []
