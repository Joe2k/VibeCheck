from vibecheck.app.explorer import engine_scores, layout_2d, place_points, summary
from vibecheck.evaluation.metrics import run_systems


def test_place_points_sit_in_the_unit_square(index):
    points = place_points(index)
    assert len(points) == 6 and all(0 <= p["x"] <= 1 and 0 <= p["y"] <= 1 for p in points)
    cozy = next(p for p in points if p["id"] == "p_cozy")
    assert cozy["n"] == 3 and cozy["neg"] == round(1 / 3, 3)


def test_layout_spreads_places_out():
    import numpy as np

    xy = layout_2d(np.eye(8, 4, dtype=np.float32))
    assert xy.shape == (8, 2) and xy.min() == 0 and xy.max() == 1


def test_summary_counts_the_world(index):
    s = summary(index)
    assert s["places"] == 6 and s["sentences"] == 16 and sum(s["sentiment"].values()) == 16


def test_engine_scores_cover_every_system_on_the_test_split(index, test_set, grades):
    runs = run_systems(index, test_set, ["S1", "S4"])
    out = engine_scores(runs, grades, test_set, {"S4": "VibeCheck"})
    assert [r["system"] for r in out["rows"]] == ["S1", "S4"] and out["rows"][1]["name"] == "VibeCheck"
    assert {"p_at_5", "mrr", "ndcg_at_10"} <= out["rows"][0].keys()
    assert out["views"][0]["label"] == "All" and sum(v["n"] for v in out["views"][1:]) == out["views"][0]["n"]
