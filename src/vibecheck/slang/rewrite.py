"""S5: an LLM rewrites the search in plain English. The bar to compare S4 against."""

from collections.abc import Callable

import pandas as pd

from vibecheck import llm
from vibecheck.config import MODELS, REWRITE_PROMPT


def _clean(reply: str) -> str:
    """First non-blank line of the reply, without surrounding quotes."""
    line = next((ln for ln in reply.splitlines() if ln.strip()), "")
    return line.strip().strip("\"'`").strip()


def rewrite(query: str, complete_fn: Callable[[str, str], str] = llm.complete) -> str:
    """The LLM's plain-English version of `query`, or `query` itself if the call fails."""
    if not query.strip():
        return query
    try:
        reply = complete_fn(MODELS["rewriter"], f"{REWRITE_PROMPT}\n\nSearch: {query}")
    except llm.LLMError:
        return query
    return _clean(reply) or query


def rewrite_all(test_set: pd.DataFrame, complete_fn: Callable[[str, str], str] = llm.complete) -> None:
    """Rewrite every test search once, to warm the cache, and report how many fell back."""
    texts = test_set["text"].drop_duplicates().tolist()
    same = sum(rewrite(t, complete_fn) == t for t in texts)
    print(f"rewrote {len(texts)} searches; {same} came back unchanged (failed calls fall back to the query)")
