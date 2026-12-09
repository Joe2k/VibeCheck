"""Run the systems, pool the places, score them (P@5, MRR, nDCG@10), and check the scores hold up."""

from pathlib import Path

import pandas as pd

from vibecheck.config import BOOTSTRAP_N, SPLIT_SEED
from vibecheck.search.index import SearchIndex

RUN_COLUMNS = ["query_id", "system", "rank", "gmap_id", "score"]
SCORE_COLUMNS = ["query_id", "system", "p_at_5", "mrr", "ndcg_at_10"]
LABEL_COLUMNS = ["query_id", "gmap_id", "labeler", "grade"]

# --- Runs and pools (Task 8) ---


def run_systems(index: SearchIndex, test_set: pd.DataFrame, systems: list[str]) -> pd.DataFrame:
    """One row per (query, system, result); rank starts at 1. Stub until Task 8."""
    return pd.DataFrame(columns=RUN_COLUMNS)


def pool_pairs(runs: pd.DataFrame) -> pd.DataFrame:
    """Unique (query_id, gmap_id) pairs across all systems. Stub until Task 8."""
    return pd.DataFrame(columns=["query_id", "gmap_id"])


# --- Scores (Task 9) ---


def score(runs: pd.DataFrame, grades: pd.DataFrame, mrr_k: int = 10) -> pd.DataFrame:
    """P@5, MRR and nDCG@10 per query and system. Stub until Task 9."""
    return pd.DataFrame(columns=SCORE_COLUMNS)


def majority_label(labels: pd.DataFrame) -> pd.DataFrame:
    """The most common of the 3 human grades per pair (the median on a 3-way tie). Stub until Task 9."""
    return pd.DataFrame(columns=["query_id", "gmap_id", "grade"])


def paired_bootstrap(
    scores: pd.DataFrame,
    a: str,
    b: str,
    metric: str = "ndcg_at_10",
    n: int = BOOTSTRAP_N,
    seed: int = SPLIT_SEED,
) -> tuple[float, float, float]:
    """Mean of a - b over queries, with a 95% interval. Stub until Task 9."""
    return float("nan"), float("nan"), float("nan")


def weighted_kappa(a: pd.Series, b: pd.Series) -> float:
    """Quadratic-weighted Cohen's kappa between two graders. Stub until Task 9."""
    return float("nan")


# --- Human labels (Task 10) ---


def labeling_sheet(
    index: SearchIndex, runs: pd.DataFrame, test_set: pd.DataFrame, n_queries: int = 20, k: int = 5
) -> pd.DataFrame:
    """Shuffled pairs to hand-label, with no system names. Stub until Task 10."""
    return pd.DataFrame(columns=["query_id", "gmap_id", "query", "gloss", "card_text"])


def read_labels(path: Path) -> pd.DataFrame:
    """Read the exported labeling sheet. Stub until Task 10."""
    return pd.DataFrame(columns=LABEL_COLUMNS)
