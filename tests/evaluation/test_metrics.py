import math

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import cohen_kappa_score

from vibecheck.config import BOOTSTRAP_N, SPLIT_SEED
from vibecheck.evaluation.metrics import (
    SCORE_COLUMNS,
    error_table,
    kappa_table,
    majority_label,
    mean_scores,
    paired_bootstrap,
    score,
    weighted_kappa,
)


def runs_of(rows):
    """rows: (query_id, system, rank, gmap_id)."""
    df = pd.DataFrame(rows, columns=["query_id", "system", "rank", "gmap_id"])
    return df.assign(score=1.0)


# --- score() ---


def test_ndcg_uses_the_pooled_ideal():
    runs = pd.DataFrame(
        {"query_id": ["q"] * 2, "system": ["A", "B"], "rank": [1, 1], "gmap_id": ["x", "y"], "score": [1, 1]}
    )
    grades = pd.DataFrame({"query_id": ["q", "q"], "gmap_id": ["x", "y"], "grade": [3, 1]})
    s = score(runs, grades).set_index("system")
    ideal = 3 + 1 / math.log2(3)  # pooled: x (3) then y (1)
    assert s.loc["A", "ndcg_at_10"] == pytest.approx(3 / ideal)
    assert s.loc["B", "ndcg_at_10"] == pytest.approx(1 / ideal)  # B's own ideal would give 1.0


def test_short_lists_count_missing_as_not_relevant(grades):
    runs = pd.DataFrame({"query_id": ["q005"], "system": ["S1"], "rank": [1], "gmap_id": ["p_dive"], "score": [1]})
    row = score(runs, grades).iloc[0]
    assert row["p_at_5"] == 0.2 and row["mrr"] == 1.0


def test_mrr_k_cuts_the_list(grades):
    runs = pd.DataFrame(
        {
            "query_id": ["q005"] * 2,
            "system": ["S1"] * 2,
            "rank": [1, 6],
            "gmap_id": ["p_lounge", "p_dive"],
            "score": [2, 1],
        }
    )
    assert score(runs, grades).iloc[0]["mrr"] == pytest.approx(1 / 6)
    assert score(runs, grades, mrr_k=5).iloc[0]["mrr"] == 0


def test_exact_scores_by_rank_not_row_order(grades):
    # q001 grades: p_fancy 3, p_lounge 2, p_taco 0. Rows are shuffled; rank decides.
    runs = runs_of([("q001", "S", 3, "p_fancy"), ("q001", "S", 1, "p_taco"), ("q001", "S", 2, "p_cozy")])
    row = score(runs, grades).iloc[0]
    assert row["p_at_5"] == pytest.approx(1 / 5) and row["mrr"] == pytest.approx(1 / 3)
    ideal = 3 + 2 / math.log2(3) + 0 / 2
    assert row["ndcg_at_10"] == pytest.approx((3 / math.log2(4)) / ideal)


def test_only_the_top_5_and_top_10_count(grades):
    runs = runs_of([("q001", "S", 6, "p_fancy"), ("q001", "S", 11, "p_lounge")])
    row = score(runs, grades).iloc[0]
    assert row["p_at_5"] == 0 and row["ndcg_at_10"] == pytest.approx((3 / math.log2(7)) / (3 + 2 / math.log2(3)))


def test_ungraded_and_failed_grades_count_as_zero():
    grades = pd.DataFrame({"query_id": ["q", "q"], "gmap_id": ["x", "y"], "grade": [np.nan, 2]})
    runs = runs_of([("q", "S", 1, "x"), ("q", "S", 2, "z"), ("q", "S", 3, "y")])
    with pytest.warns(UserWarning, match="1 grade is NaN"):
        row = score(runs, grades).iloc[0]
    assert row["mrr"] == pytest.approx(1 / 3) and row["ndcg_at_10"] == pytest.approx((2 / 2) / 2)


def test_a_system_with_no_results_for_a_query_scores_zero(grades):
    runs = runs_of([("q001", "A", 1, "p_fancy"), ("q002", "A", 1, "p_cozy"), ("q002", "B", 1, "p_cozy")])
    s = score(runs, grades).set_index(["query_id", "system"])
    assert len(s) == 4 and s.loc[("q001", "B")].tolist() == [0, 0, 0]
    assert s.loc[("q001", "A"), "ndcg_at_10"] == pytest.approx(3 / (3 + 2 / math.log2(3)))


def test_nothing_relevant_anywhere_scores_zero_not_nan():
    grades = pd.DataFrame({"query_id": ["q"], "gmap_id": ["x"], "grade": [0]})
    row = score(runs_of([("q", "S", 1, "x")]), grades).iloc[0]
    assert row[["p_at_5", "mrr", "ndcg_at_10"]].tolist() == [0, 0, 0]


def test_score_columns_and_empty_runs(grades):
    assert score(runs_of([("q001", "S", 1, "p_fancy")]), grades).columns.tolist() == SCORE_COLUMNS
    empty = score(runs_of([]), grades)
    assert empty.empty and empty.columns.tolist() == SCORE_COLUMNS


def test_bad_inputs_raise(grades):
    with pytest.raises(ValueError, match="graded twice"):
        score(runs_of([("q001", "S", 1, "p_fancy")]), pd.concat([grades, grades.head(1)]))
    with pytest.raises(ValueError, match="rank"):
        score(runs_of([("q001", "S", 1, "p_fancy"), ("q001", "S", 1, "p_taco")]), grades)
    with pytest.raises(ValueError, match="rank"):
        score(runs_of([("q001", "S", 0, "p_fancy")]), grades)


# --- majority_label() ---


def test_majority_label():
    labels = pd.DataFrame(
        {
            "query_id": ["q"] * 6,
            "gmap_id": ["x"] * 3 + ["y"] * 3,
            "labeler": ["J", "S", "P"] * 2,
            "grade": [2, 2, 0, 0, 1, 3],
        }
    )
    assert majority_label(labels)["grade"].tolist() == [2, 1]


def test_majority_label_columns_and_unanimous():
    labels = pd.DataFrame({"query_id": ["q"] * 3, "gmap_id": ["x"] * 3, "labeler": ["J", "S", "P"], "grade": [3] * 3})
    out = majority_label(labels)
    assert out.columns.tolist() == ["query_id", "gmap_id", "grade"] and out.values.tolist() == [["q", "x", 3]]


# --- paired_bootstrap() ---


def scores_of(a, b):
    n = len(a)
    return pd.DataFrame(
        {"query_id": [f"q{i:03}" for i in range(n)] * 2, "system": ["A"] * n + ["B"] * n, "ndcg_at_10": a + b}
    )


def test_bootstrap_of_a_constant_gap():
    s = pd.DataFrame(
        {
            "query_id": [f"q{i}" for i in range(20)] * 2,
            "system": ["A"] * 20 + ["B"] * 20,
            "ndcg_at_10": [0.6] * 20 + [0.5] * 20,
        }
    )
    mean, lo, hi = paired_bootstrap(s, "A", "B")
    assert round(mean, 6) == round(lo, 6) == round(hi, 6) == 0.1


def test_bootstrap_is_paired_by_query_and_repeatable():
    rng = np.random.default_rng(0)
    a = rng.uniform(size=30).tolist()
    s = scores_of(a, [x - 0.05 for x in a])  # big per-query spread, constant pairwise gap
    assert paired_bootstrap(s, "A", "B", n=500) == pytest.approx((0.05, 0.05, 0.05))
    noisy = scores_of(a, rng.uniform(size=30).tolist())
    first = paired_bootstrap(noisy, "A", "B", n=500)
    mean, lo, hi = first
    assert lo < mean < hi and first == paired_bootstrap(noisy, "A", "B", n=500)
    assert first != paired_bootstrap(noisy, "A", "B", n=500, seed=1)


def test_bootstrap_uses_only_queries_both_systems_have_and_checks_names():
    s = scores_of([0.9, 0.5], [0.4, 0.5]).drop(index=[0])  # A lost q0: only q1 is shared
    assert paired_bootstrap(s, "A", "B", n=100) == pytest.approx((0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="no queries"):
        paired_bootstrap(s, "A", "C")


# --- weighted_kappa() ---


def g(values, places=None):
    """One grader's grades, indexed by (query_id, gmap_id)."""
    places = places or [f"p{i}" for i in range(len(values))]
    return pd.Series(values, index=pd.MultiIndex.from_product([["q"], places], names=["query_id", "gmap_id"]))


def test_kappa_perfect_and_quadratic():
    a = g([0, 1, 2, 3, 0, 1, 2, 3])
    assert weighted_kappa(a, a) == pytest.approx(1.0)
    near = weighted_kappa(a, g([0, 1, 2, 2, 0, 1, 2, 2]))  # off by one on the 3s
    far = weighted_kappa(a, g([0, 1, 2, 0, 0, 1, 2, 0]))  # off by three on the 3s
    assert 0 < far < near < 1


def test_kappa_pairs_by_query_and_place_not_row_order():
    a = g([0, 1, 2, 3, 0, 1, 2, 3])
    assert weighted_kappa(a, a.sample(frac=1, random_state=1)) == pytest.approx(1.0)


def test_kappa_skips_missing():
    a = g([0, 3, 1, 2], ["p", "q", "r", "s"])
    b = g([np.nan, 2, 1, 3, 0], ["s", "r", "q", "p", "t"])  # s is missing in b, t in a
    assert weighted_kappa(a, b) == pytest.approx(weighted_kappa(g([0, 3, 1]), g([3, 1, 2])))


def test_kappa_needs_grades_indexed_by_query_and_place_once():
    with pytest.raises(ValueError, match="query_id, gmap_id"):
        weighted_kappa(pd.Series([0, 1, 2]), pd.Series([0, 1, 2]))
    twice = g([1, 2], ["p", "p"])
    with pytest.raises(ValueError, match="twice"):
        weighted_kappa(twice, twice)


def test_kappa_weights_use_the_full_0_to_3_scale():
    a, b = [0, 1, 3, 3, 0], [1, 0, 3, 0, 0]  # nobody used grade 2
    full = cohen_kappa_score(a, b, weights="quadratic", labels=[0, 1, 2, 3])
    assert (
        weighted_kappa(g(a), g(b)) == pytest.approx(full) != pytest.approx(cohen_kappa_score(a, b, weights="quadratic"))
    )


def test_the_ideal_counts_only_the_10_best_graded_places():
    grades = pd.DataFrame({"query_id": "q", "gmap_id": [f"p{i}" for i in range(12)], "grade": [3] * 12})
    runs = runs_of([("q", "S", r, f"p{r - 1}") for r in range(1, 11)])
    assert score(runs, grades).iloc[0]["ndcg_at_10"] == pytest.approx(1.0)


def test_bootstrap_interval_is_the_95_percent_one_from_full_size_resamples():
    rng = np.random.default_rng(3)
    s = scores_of(rng.uniform(size=75).tolist(), rng.uniform(size=75).tolist())
    d = s[s.system == "A"]["ndcg_at_10"].to_numpy() - s[s.system == "B"]["ndcg_at_10"].to_numpy()
    # d is in query_id order, as paired_bootstrap's pivot sorts it (scores_of zero-pads the ids).
    means = d[np.random.default_rng(SPLIT_SEED).integers(0, 75, size=(BOOTSTRAP_N, 75))].mean(axis=1)
    assert paired_bootstrap(s, "A", "B") == pytest.approx((d.mean(), *np.percentile(means, [2.5, 97.5])))


def test_majority_label_skips_missing_labels_and_takes_the_lower_of_two():
    labels = pd.DataFrame(
        {
            "query_id": ["q"] * 9,
            "gmap_id": ["x"] * 3 + ["y"] * 3 + ["z"] * 3,
            "labeler": ["J", "S", "P"] * 3,
            "grade": [2, np.nan, 2, 1, 3, np.nan, np.nan, np.nan, np.nan],
        }
    )
    out = majority_label(labels)
    assert out[["gmap_id", "grade"]].values.tolist() == [["x", 2], ["y", 1]]  # z has no labels: left out


@pytest.mark.parametrize(
    "runs",
    [
        [("q001", "S", 1, "p_fancy"), ("q001", "S", 2, "p_fancy")],  # same place twice in one list
        [("q001", "S", 1.5, "p_fancy")],  # not a whole number
    ],
)
def test_bad_run_lists_raise(grades, runs):
    with pytest.raises(ValueError):
        score(runs_of(runs), grades)


def test_grades_outside_0_to_3_raise(grades):
    bad = grades.assign(grade=grades["grade"].replace(3, 5))
    with pytest.raises(ValueError, match="0-3"):
        score(runs_of([("q001", "S", 1, "p_fancy")]), bad)
    with pytest.raises(ValueError, match="0-3"):
        weighted_kappa(g([0, 1, 4]), g([0, 1, 1]))
    with pytest.raises(ValueError, match="0-3"):
        weighted_kappa(g([0, 1, 1.6]), g([0, 1, 1]))
    with pytest.raises(ValueError, match="0-3"):
        weighted_kappa(g([0, 1, 1]), g([0, 1, 4]))
    labels = pd.DataFrame({"query_id": ["q"], "gmap_id": ["x"], "labeler": ["J"], "grade": [7]})
    with pytest.raises(ValueError, match="0-3"):
        majority_label(labels)


def test_queries_and_systems_with_no_results_anywhere_score_zero(grades):
    runs = runs_of([("q001", "A", 1, "p_fancy")])  # q002 and system B returned nothing at all
    s = score(runs, grades, query_ids=["q001", "q002"], systems=["A", "B"]).set_index(["query_id", "system"])
    assert len(s) == 4
    assert s.loc[("q001", "A"), "p_at_5"] > 0
    assert (s.drop(("q001", "A"))[["p_at_5", "mrr", "ndcg_at_10"]] == 0).all().all()


# --- Tables for notebook 08 ---


AB = ["A", "B"]


def all_scores(test_set, systems=("A", "B")):
    """One score row per (query, system): ndcg = query number / 10 for A, 0 for B; p_at_5 and mrr = 1 for A."""
    rows = [
        (q, s, float(s == "A"), float(s == "A"), int(q[1:]) / 10 * (s == "A"))
        for q in test_set["query_id"]
        for s in systems
    ]
    return pd.DataFrame(rows, columns=SCORE_COLUMNS)


def test_mean_scores_averages_only_the_given_queries(test_set):
    test = test_set[test_set["split"] == "test"]  # q003 (plain), q004 (slang), q005 (plain)
    table = mean_scores(all_scores(test_set), test, systems=AB)
    assert table.index.tolist() == ["A", "B"] and table.columns.tolist() == ["p_at_5", "mrr", "ndcg_at_10"]
    assert table.loc["A", "ndcg_at_10"] == pytest.approx(0.4) and table.loc["B"].tolist() == [0, 0, 0]


def test_mean_scores_by_kind(test_set):
    test = test_set[test_set["split"] == "test"]
    table = mean_scores(all_scores(test_set), test, by="kind", systems=AB)
    assert table.index.tolist() == [("plain", "A"), ("plain", "B"), ("slang", "A"), ("slang", "B")]
    assert table.loc[("plain", "A"), "ndcg_at_10"] == pytest.approx(0.4)
    assert table.loc[("slang", "A"), "ndcg_at_10"] == pytest.approx(0.4)


def test_mean_scores_refuses_a_missing_query_or_system(test_set):
    test = test_set[test_set["split"] == "test"]
    scores = all_scores(test_set)
    with pytest.raises(ValueError, match="missing"):
        mean_scores(scores[scores["query_id"] != "q004"], test, systems=AB)  # q004 never ran: would shrink the mean
    with pytest.raises(ValueError, match="missing"):
        mean_scores(scores.drop(index=scores.index[-1]), test, systems=AB)  # one (query, system) gone
    with pytest.raises(ValueError, match="missing"):
        mean_scores(scores[scores["system"] == "A"], test, systems=AB)  # B never ran at all


def test_kappa_table_has_every_labeler_pair_and_the_grader():
    pairs = [("q", f"p{i}") for i in range(8)]
    j, s, p = [0, 1, 2, 3, 0, 1, 2, 3], [0, 1, 2, 2, 0, 1, 3, 3], [1, 1, 2, 3, 0, 0, 2, 3]
    labels = pd.DataFrame(
        [
            (q, g, name, grade)
            for name, col in zip("JSP", [j, s, p], strict=True)
            for (q, g), grade in zip(pairs, col, strict=True)
        ],
        columns=["query_id", "gmap_id", "labeler", "grade"],
    )
    grader = [0, 1, 2, 3, 1, 1, 2, np.nan]  # the last pair failed to grade: skipped
    grades = pd.DataFrame({"query_id": "q", "gmap_id": [g for _, g in pairs], "grade": grader})
    table = kappa_table(labels, grades)
    assert table.index.tolist() == ["J vs P", "J vs S", "P vs S", "majority vs grader"]
    assert table.loc["J vs S", "kappa"] == pytest.approx(weighted_kappa(g(j), g(s)))
    majority = majority_label(labels).set_index(["query_id", "gmap_id"])["grade"]
    assert table.loc["majority vs grader", "kappa"] == pytest.approx(weighted_kappa(majority, g(grader)))
    assert table["pairs"].tolist() == [8, 8, 8, 7]


def test_kappa_table_gives_nan_when_two_raters_share_no_pairs():
    labels = pd.DataFrame(
        [("q", "a", "J", 1), ("q", "b", "J", 2), ("q", "c", "S", 3)],
        columns=["query_id", "gmap_id", "labeler", "grade"],
    )
    grades = pd.DataFrame({"query_id": "q", "gmap_id": ["z"], "grade": [2]})  # grader graded none of them
    table = kappa_table(labels, grades)
    assert table["pairs"].tolist() == [0, 0]
    assert table["kappa"].isna().all()


def test_error_table_shows_the_worst_practice_queries(index, test_set, grades):
    runs = runs_of(
        [
            ("q001", "S4", 1, "p_taco"),  # practice, grade 0
            ("q001", "S4", 2, "p_cozy"),  # not graded
            ("q001", "S4", 3, "p_fancy"),  # grade 3
            ("q001", "S4", 4, "p_lounge"),  # past the top 3
            ("q002", "S4", 1, "p_cozy"),  # practice, perfect
            ("q003", "S4", 1, "p_dive"),  # test: never shown
            ("q002", "S3", 1, "p_dive"),  # another system: ignored
        ]
    )
    table = error_table(index, score(runs, grades), runs, grades, test_set, system="S4", n=1)
    assert table.columns.tolist() == ["query_id", "kind", "text", "gloss", "p_at_5", "ndcg_at_10", "slang", "top 3"]
    row = table.iloc[0]
    assert len(table) == 1 and row["query_id"] == "q001"
    assert row["slang"] == "boujee: Fancy, upscale and luxurious."
    assert row["top 3"] == "Taco Corner (0), Cozy Corner Cafe (?), Gilded Steakhouse (3)"
    both = error_table(index, score(runs, grades), runs, grades, test_set, system="S4")
    assert both["query_id"].tolist() == ["q001", "q002"] and both.iloc[1]["slang"] == "none"
