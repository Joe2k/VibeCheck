"""Quick check that every system returns results on real data: run 3 searches through every system.

uv run poe smoke    # exits 1 if any system finds nothing for "cozy cafe"
"""

import sys
import time

import pandas as pd

from vibecheck.config import SMOKE_QUERIES
from vibecheck.search.hybrid import search
from vibecheck.search.index import SearchIndex, load_index
from vibecheck.search.systems import SYSTEMS

MUST_FIND = "cozy cafe"


def smoke(index: SearchIndex, queries: list[str] = SMOKE_QUERIES) -> pd.DataFrame:
    """One row per (query, system): how many places it returned and the top one."""
    rows = []
    for query in queries:
        for system in SYSTEMS:
            results = search(index, query, system)
            rows.append((query, system, len(results), results[0].gmap_id if results else None))
    return pd.DataFrame(rows, columns=["query", "system", "n_results", "top_gmap_id"])


def failures(table: pd.DataFrame) -> list[str]:
    """Systems that found nothing for MUST_FIND."""
    return table.loc[(table["query"] == MUST_FIND) & (table["n_results"] == 0), "system"].tolist()


def main(index: SearchIndex) -> int:
    """Print the smoke table with place names; 1 if any system failed MUST_FIND, else 0."""
    start = time.perf_counter()
    table = smoke(index)
    names = table["top_gmap_id"].map(index.places["name"])
    print(table.assign(top_place=names).drop(columns="top_gmap_id").to_string(index=False))
    print(f"\n{len(table)} searches in {time.perf_counter() - start:.1f} s")
    if failed := failures(table):
        print(f"FAIL: {', '.join(failed)} found nothing for {MUST_FIND!r}")
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    try:
        index = load_index()
    except FileNotFoundError as err:  # the message already says how to get the files
        sys.exit(f"FAIL: {err}")
    sys.exit(main(index))
