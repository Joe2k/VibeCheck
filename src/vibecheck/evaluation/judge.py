"""LLM grader: how well each place fits each search, 0-3."""

from collections.abc import Callable

import pandas as pd

from vibecheck import llm
from vibecheck.schema import GraderCard
from vibecheck.search.index import SearchIndex


def grader_card(index: SearchIndex, gmap_id: str, gloss: str) -> GraderCard:
    """The place's 3 sentences closest to the gloss, with no vibe tags. Stub until Task 25."""
    return GraderCard(gmap_id, "", "", None, ())


def judge(
    index: SearchIndex,
    pairs: pd.DataFrame,
    test_set: pd.DataFrame,
    complete_fn: Callable[[str, str], str] = llm.complete,
) -> pd.DataFrame:
    """Grade every (query_id, gmap_id) pair: columns query_id, gmap_id, grade, model. Stub until Task 25."""
    return pd.DataFrame(columns=["query_id", "gmap_id", "grade", "model"])
