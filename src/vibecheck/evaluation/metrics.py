"""Run the systems, pool the places, score them (P@5, MRR, nDCG@10), and check the scores hold up."""

import warnings
from collections.abc import Iterable
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from vibecheck.config import BOOTSTRAP_N, RELEVANT_GRADE, SPLIT_SEED
from vibecheck.evaluation.judge import grader_card
from vibecheck.schema import GraderCard
from vibecheck.search.hybrid import search
from vibecheck.search.index import SearchIndex
from vibecheck.search.systems import SYSTEMS
from vibecheck.slang.expand import expand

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


def _paired(a: pd.Series, b: pd.Series) -> pd.DataFrame:
    """The two graders side by side, on the index labels both have, without missing grades."""
    return pd.concat([a, b], axis=1, join="inner").dropna()


def weighted_kappa(a: pd.Series, b: pd.Series) -> float:
    """Quadratic-weighted Cohen's kappa between two graders, skipping missing grades.

    Both Series must be indexed by (query_id, gmap_id), so grades pair up by place, never by row order.
    """
    for s in (a, b):
        if list(s.index.names) != ["query_id", "gmap_id"]:
            raise ValueError("index each grader's grades by (query_id, gmap_id), e.g. df.set_index([...])['grade']")
        if s.index.duplicated().any():
            raise ValueError("a (query_id, gmap_id) pair is graded twice by one grader")
    pair = _paired(a, b)
    _check_grades(pair.iloc[:, 0])
    _check_grades(pair.iloc[:, 1])
    return float(
        cohen_kappa_score(pair.iloc[:, 0].astype(int), pair.iloc[:, 1].astype(int), weights="quadratic", labels=GRADES)
    )


# --- Human labels (Task 10) ---


def _card_text(card: GraderCard) -> str:
    """The card as the grader sees it: name (category, price), then one line per sentence."""
    head = f"{card.name} ({card.category}{', ' + card.price if card.price else ''})"
    return "\n".join([head, *(f"- {sentence}" for sentence in card.sentences)])


def labeling_sheet(
    index: SearchIndex, runs: pd.DataFrame, test_set: pd.DataFrame, n_queries: int = 20, k: int = 5
) -> pd.DataFrame:
    """Pairs to hand-label, with no system names and an empty `grade` column to fill in.

    Labelers see the gloss and the card, exactly what the LLM judge sees, so both grade the same thing. Each
    query's rows stay together, shuffled inside, which still hides the system. Humans grade only the top k
    (default 5): the labels check the judge (kappa) and, if it fails, stand in for it on P@5 and MRR@5.

    Pools every system's top k for n_queries queries drawn at random (seeded, so the same every time) from the
    rows passed in, or all of them if there are fewer; the card is built from the gloss. Pass practice rows for
    the trial sheet and test rows for the real one.
    Labels flow: each labeler fills the grade column in their own copy and exports it as CSV; the exports are
    concatenated with a `labeler` column, read with read_labels(path) and saved to config.HUMAN_LABELS_PATH.
    """
    n = min(n_queries, len(test_set))
    queries = test_set.sort_values("query_id").sample(n=n, random_state=SPLIT_SEED).set_index("query_id")
    pairs = pool_pairs(runs[runs["query_id"].isin(queries.index) & (runs["rank"] <= k)])
    rows = [
        (
            query_id,
            gmap_id,
            queries.at[query_id, "gloss"],
            _card_text(grader_card(index, gmap_id, queries.at[query_id, "gloss"])),
        )
        for query_id, gmap_id in zip(pairs["query_id"], pairs["gmap_id"], strict=True)
    ]
    sheet = pd.DataFrame(rows, columns=["query_id", "gmap_id", "gloss", "card_text"]).assign(grade=np.nan)
    sheet = sheet.sample(frac=1, random_state=SPLIT_SEED)
    return sheet.sort_values("query_id", kind="stable").reset_index(drop=True)


def read_labels(path: Path) -> pd.DataFrame:
    """Read the exported labeling sheet (long format). A blank grade stays NaN; grades must be whole numbers 0-3.

    Every row needs a labeler, and a labeler can grade a pair only once (an export pasted twice would double-count).
    """
    ids = {"query_id": str, "gmap_id": str, "labeler": str}
    labels = pd.read_csv(path, usecols=LABEL_COLUMNS, dtype=ids)[LABEL_COLUMNS]
    if labels["labeler"].isna().any() or (labels["labeler"].str.strip() == "").any():
        raise ValueError("every row needs a labeler")
    if labels.duplicated(["query_id", "gmap_id", "labeler"]).any():
        raise ValueError("a labeler graded the same (query_id, gmap_id) twice: was an export pasted in twice?")
    labels["grade"] = pd.to_numeric(labels["grade"])  # raises ValueError on text
    _check_grades(labels["grade"])
    return labels


# --- Tables for notebook 08 (Task 12) ---


def mean_scores(
    scores: pd.DataFrame, queries: pd.DataFrame, by: str | None = None, systems: Iterable[str] = tuple(SYSTEMS)
) -> pd.DataFrame:
    """Mean P@5 / MRR / nDCG@10 per system (or per `by` column of `queries`, then system) over exactly `queries`.

    Raises if any (query, system) is missing, since a gap would shrink the mean: pass score() the query_ids and systems.
    """
    systems = list(systems)
    scores = scores[scores["query_id"].isin(queries["query_id"]) & scores["system"].isin(systems)]
    if len(scores) != len(queries) * len(systems):
        raise ValueError(f"missing scores: {len(scores)} rows for {len(queries)} queries x {len(systems)} systems")
    keys = ["system"] if by is None else [by, "system"]
    scores = scores.merge(queries[["query_id", *keys[:-1]]], on="query_id")
    return scores.groupby(keys)[SCORE_COLUMNS[2:]].mean()


def kappa_table(labels: pd.DataFrame, grades: pd.DataFrame) -> pd.DataFrame:
    """Weighted kappa (and pairs compared) for each pair of human labelers, then majority_label vs the grader.

    Two raters with no graded pairs in common get NaN kappa (and 0 pairs).
    """
    keys = ["query_id", "gmap_id"]
    wide = labels.pivot_table(index=keys, columns="labeler", values="grade", aggfunc="first")
    comparisons = {f"{a} vs {b}": (wide[a], wide[b]) for a, b in combinations(sorted(wide.columns), 2)}
    comparisons["majority vs grader"] = (
        majority_label(labels).set_index(keys)["grade"],
        grades.set_index(keys)["grade"],
    )
    rows = {
        name: (weighted_kappa(a, b) if (n := len(_paired(a, b))) else np.nan, n) for name, (a, b) in comparisons.items()
    }
    return pd.DataFrame.from_dict(rows, orient="index", columns=["kappa", "pairs"])


def error_table(
    index: SearchIndex,
    scores: pd.DataFrame,
    runs: pd.DataFrame,
    grades: pd.DataFrame,
    test_set: pd.DataFrame,
    system: str = "S4",
    n: int = 10,
) -> pd.DataFrame:
    """The `n` practice queries where `system` does worst (lowest nDCG@10, then P@5), with its slang hits
    (from expand on `index`) and its top 3 places as "name (grade)"; "?" marks an ungraded place."""
    practice = test_set[test_set["split"] == "practice"]
    worst = (
        scores[(scores["system"] == system) & scores["query_id"].isin(practice["query_id"])]
        .sort_values(["ndcg_at_10", "p_at_5", "query_id"])
        .head(n)
        .merge(practice, on="query_id")
    )
    grade_of = grades.set_index(["query_id", "gmap_id"])["grade"].dropna().to_dict()
    top = runs[(runs["system"] == system) & (runs["rank"] <= 3)].sort_values("rank")
    names = index.places["name"]

    def label(query_id: str, gmap_id: str) -> str:
        grade = grade_of.get((query_id, gmap_id))
        return f"{names[gmap_id]} ({'?' if grade is None else f'{grade:.0f}'})"

    worst["slang"] = [
        "; ".join(f"{h.term}: {h.meaning}" for h in expand(index.lexicon, index.encoder, text, index.common_words).hits)
        or "none"
        for text in worst["text"]
    ]
    worst["top 3"] = [
        ", ".join(label(q, g) for g in top.loc[top["query_id"] == q, "gmap_id"]) for q in worst["query_id"]
    ]
    return worst[["query_id", "kind", "text", "gloss", "p_at_5", "ndcg_at_10", "slang", "top 3"]]
