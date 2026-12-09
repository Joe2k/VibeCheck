"""Run the systems, pool the places, score them (P@5, MRR, nDCG@10), and check the scores hold up."""

import warnings
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from vibecheck.config import BOOTSTRAP_N, RELEVANT_GRADE, SPLIT_SEED
from vibecheck.search.hybrid import search
from vibecheck.search.index import SearchIndex

RUN_COLUMNS = ["query_id", "system", "rank", "gmap_id", "score"]
GRADES = [0, 1, 2, 3]
SCORE_COLUMNS = ["query_id", "system", "p_at_5", "mrr", "ndcg_at_10"]
LABEL_COLUMNS = ["query_id", "gmap_id", "labeler", "grade"]

# --- Runs and pools (Task 8) ---


def run_systems(index: SearchIndex, test_set: pd.DataFrame, systems: list[str]) -> pd.DataFrame:
    """One row per (query, system, result); rank starts at 1. Searches the query text, not the gloss."""
    rows = [
        (query_id, system, rank, result.gmap_id, result.score)
        for query_id, text in zip(test_set["query_id"], test_set["text"], strict=True)
        for system in systems
        for rank, result in enumerate(search(index, text, system), start=1)
    ]
    return pd.DataFrame(rows, columns=RUN_COLUMNS)


def pool_pairs(runs: pd.DataFrame) -> pd.DataFrame:
    """Unique (query_id, gmap_id) pairs across all systems."""
    return runs[["query_id", "gmap_id"]].drop_duplicates().reset_index(drop=True)


# --- Scores (Task 9) ---


def _check_grades(grades: pd.Series) -> None:
    """Raise unless every grade that's there is a whole number from 0 to 3."""
    if not grades.dropna().isin(GRADES).all():
        raise ValueError("grades must be whole numbers 0-3")


def _dcg(gains: np.ndarray) -> float:
    """Discounted cumulative gain of grades in rank order 1, 2, ...: sum of grade / log2(rank + 1)."""
    return float((gains / np.log2(np.arange(2, len(gains) + 2))).sum())


def _query_scores(ranked: list[float], ideal: float, mrr_k: int) -> tuple[float, float, float]:
    """P@5, MRR@mrr_k and nDCG@10 for one list of grades, where ranked[i] is the grade at rank i + 1."""
    relevant = [g >= RELEVANT_GRADE for g in ranked]
    p_at_5 = sum(relevant[:5]) / 5  # always out of 5: missing slots are not relevant
    mrr = next((1 / (i + 1) for i, r in enumerate(relevant[:mrr_k]) if r), 0.0)
    ndcg = _dcg(np.array(ranked[:10])) / ideal if ideal > 0 else 0.0
    return p_at_5, mrr, ndcg


def score(
    runs: pd.DataFrame,
    grades: pd.DataFrame,
    mrr_k: int = 10,
    query_ids: Iterable[str] | None = None,
    systems: Iterable[str] | None = None,
) -> pd.DataFrame:
    """P@5, MRR and nDCG@10 per query and system. Ungraded places count as grade 0.

    Every system is scored on every query; a system with no results for a query scores 0 there. Pass `query_ids`
    and `systems` (the test set's ids, the systems you ran): by default they come from `runs`, where a query no
    system found anything for, or a system that found nothing, has no rows and would be left out.
    nDCG's ideal is all graded places for the query (pooled over systems), sorted, so it's the same for every system.
    """
    if grades.duplicated(["query_id", "gmap_id"]).any():
        raise ValueError("a (query_id, gmap_id) pair is graded twice")
    _check_grades(grades["grade"])
    if failed := int(grades["grade"].isna().sum()):
        warnings.warn(
            f"{failed} grade{' is' if failed == 1 else 's are'} NaN (grading failed) and count as 0", stacklevel=2
        )
    lists_ok = not runs.duplicated(["query_id", "system", "rank"]).any() and (runs["rank"] >= 1).all()
    if not lists_ok or (runs["rank"] % 1 != 0).any() or runs.duplicated(["query_id", "system", "gmap_id"]).any():
        raise ValueError("each (query_id, system) list needs distinct places with distinct whole ranks from 1")
    grade_of = grades.set_index(["query_id", "gmap_id"])["grade"].fillna(0).to_dict()
    ideal = {q: _dcg(np.sort(g.fillna(0).to_numpy())[::-1][:10]) for q, g in grades.groupby("query_id")["grade"]}
    lists = {key: group.sort_values("rank") for key, group in runs.groupby(["query_id", "system"])}
    rows = []
    query_ids = runs["query_id"].unique() if query_ids is None else pd.unique(pd.Series(list(query_ids)))
    systems = runs["system"].unique() if systems is None else pd.unique(pd.Series(list(systems)))
    for query_id in query_ids:
        for system in systems:
            ranked = lists.get((query_id, system), runs.iloc[:0])
            gains = [0.0] * (int(ranked["rank"].max()) if len(ranked) else 0)
            for rank, gmap_id in zip(ranked["rank"], ranked["gmap_id"], strict=True):
                gains[int(rank) - 1] = float(grade_of.get((query_id, gmap_id), 0))
            rows.append((query_id, system, *_query_scores(gains, ideal.get(query_id, 0.0), mrr_k)))
    return pd.DataFrame(rows, columns=SCORE_COLUMNS)


def majority_label(labels: pd.DataFrame) -> pd.DataFrame:
    """The most common of the 3 human grades per pair (the median on a 3-way tie).

    With 2 grades left that disagree (one cell blank), the lower one wins, so one vote can't make a place relevant.
    """

    def vote(grades: pd.Series) -> int:
        counts = grades.value_counts()
        if (counts == counts.max()).sum() == 1:
            return int(counts.idxmax())
        return int(sorted(grades)[(len(grades) - 1) // 2])  # no single winner: the median (the lower one of 2)

    labels = labels.dropna(subset=["grade"])  # a blank cell; a pair with no labels left is dropped
    _check_grades(labels["grade"])
    out = labels.groupby(["query_id", "gmap_id"], sort=False)["grade"].agg(vote)
    return out.reset_index()


def paired_bootstrap(
    scores: pd.DataFrame,
    a: str,
    b: str,
    metric: str = "ndcg_at_10",
    n: int = BOOTSTRAP_N,
    seed: int = SPLIT_SEED,
) -> tuple[float, float, float]:
    """Mean of a - b over the queries both systems have, with a 95% interval from resampling those queries."""
    by_query = scores.pivot(index="query_id", columns="system", values=metric)
    if a not in by_query or b not in by_query or not (diff := (by_query[a] - by_query[b]).dropna()).size:
        raise ValueError(f"no queries scored for both {a!r} and {b!r}")
    d = diff.to_numpy()
    means = d[np.random.default_rng(seed).integers(0, len(d), size=(n, len(d)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(d.mean()), float(low), float(high)


def weighted_kappa(a: pd.Series, b: pd.Series) -> float:
    """Quadratic-weighted Cohen's kappa between two graders, skipping missing grades.

    Both Series must be indexed by (query_id, gmap_id), so grades pair up by place, never by row order.
    """
    for s in (a, b):
        if list(s.index.names) != ["query_id", "gmap_id"]:
            raise ValueError("index each grader's grades by (query_id, gmap_id), e.g. df.set_index([...])['grade']")
        if s.index.duplicated().any():
            raise ValueError("a (query_id, gmap_id) pair is graded twice by one grader")
    pair = pd.concat([a, b], axis=1, join="inner").dropna()
    _check_grades(pair.iloc[:, 0])
    _check_grades(pair.iloc[:, 1])
    return float(
        cohen_kappa_score(pair.iloc[:, 0].astype(int), pair.iloc[:, 1].astype(int), weights="quadratic", labels=GRADES)
    )


# --- Human labels (Task 10) ---


def labeling_sheet(
    index: SearchIndex, runs: pd.DataFrame, test_set: pd.DataFrame, n_queries: int = 20, k: int = 5
) -> pd.DataFrame:
    """Shuffled pairs to hand-label, with no system names. Stub until Task 10."""
    return pd.DataFrame(columns=["query_id", "gmap_id", "query", "gloss", "card_text"])


def read_labels(path: Path) -> pd.DataFrame:
    """Read the exported labeling sheet. Stub until Task 10."""
    return pd.DataFrame(columns=LABEL_COLUMNS)
