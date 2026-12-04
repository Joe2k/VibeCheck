"""Counts over places for the data stats (notebook 01)."""

from collections import Counter

import pandas as pd


def tag_counts(places: pd.DataFrame, key: str) -> pd.DataFrame:
    """How many places carry each value of one MISC tag group."""
    counts = Counter(value for misc in places["misc"] for value in misc.get(key, []))
    return pd.DataFrame(counts.most_common(), columns=[key, "places"])
