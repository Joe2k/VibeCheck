"""The 100 test searches: tag queries + hand-written + LLM drafts, split 25 practice / 75 test."""

from collections.abc import Callable

import pandas as pd

from vibecheck import llm
from vibecheck.config import SPLIT_SEED

TEST_SET_COLUMNS = ["query_id", "text", "gloss", "kind", "split", "source"]


def build_test_set(
    hand: pd.DataFrame, drafts: pd.DataFrame, tags: pd.DataFrame, seed: int = SPLIT_SEED
) -> pd.DataFrame:
    """Give ids q001.. in order tags, hand, drafts, then split practice/test. Stub until Task 7."""
    return pd.DataFrame(columns=TEST_SET_COLUMNS)


def draft_queries(
    n_batches: int = 10, per_batch: int = 10, complete_fn: Callable[[str, str], str] = llm.complete
) -> pd.DataFrame:
    """Ask the drafter LLM for test searches (text, gloss, kind, source="llm"). Stub until Task 24."""
    return pd.DataFrame(columns=["text", "gloss", "kind", "source"])
