"""S5: an LLM rewrites the search in plain English. The bar to compare S4 against."""

from collections.abc import Callable

import pandas as pd

from vibecheck import llm


def rewrite(query: str, complete_fn: Callable[[str, str], str] = llm.complete) -> str:
    """The LLM's plain-English version of `query`, or `query` itself if the call fails. Stub until Task 23."""
    return query


def rewrite_all(test_set: pd.DataFrame) -> None:
    """Rewrite every test search once, to warm the cache. Stub until Task 23."""
