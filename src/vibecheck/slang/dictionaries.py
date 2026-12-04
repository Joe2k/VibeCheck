"""Slang dictionaries: Urban Dictionary download and lookups.

uv run python -m vibecheck.slang.dictionaries    # download the Urban Dictionary dump (needs a Kaggle token)
"""

import subprocess
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from vibecheck.config import RAW_DIR, UD_CSV_PATH, UD_DATASET, UD_MIN_UPVOTE_RATIO, UD_MIN_UPVOTES


def load_ud_definitions(path: Path = UD_CSV_PATH, chunksize: int = 200_000) -> pd.DataFrame:
    """Read the Urban Dictionary CSV in chunks, keeping well-voted definitions."""
    keep = []
    for chunk in pd.read_csv(
        path,
        usecols=["word", "up_votes", "down_votes", "definition"],
        chunksize=chunksize,
        on_bad_lines="skip",
        dtype=str,
    ):
        chunk = chunk.dropna()
        up = pd.to_numeric(chunk["up_votes"], errors="coerce").fillna(0)
        down = pd.to_numeric(chunk["down_votes"], errors="coerce").fillna(0)
        ratio = up / (up + down).clip(lower=1)
        keep.append(chunk.assign(up_votes=up, ratio=ratio)[(up >= UD_MIN_UPVOTES) & (ratio >= UD_MIN_UPVOTE_RATIO)])
    return pd.concat(keep, ignore_index=True)[["word", "up_votes", "ratio", "definition"]]


def best_definitions(definitions: pd.DataFrame, terms: Iterable[str]) -> pd.Series:
    """Top-voted Urban Dictionary definition for each term (NaN if UD doesn't have it)."""
    defs = definitions.assign(term=definitions["word"].str.lower().str.strip())
    best = defs.sort_values("up_votes", ascending=False).drop_duplicates("term").set_index("term")
    return best["definition"].str.replace(";;", " ").reindex(list(terms))


def download_urban_dictionary() -> None:
    """Download and unzip the Urban Dictionary dump into data/raw. Skips it if the CSV exists."""
    if UD_CSV_PATH.exists():
        print(f"{UD_CSV_PATH.name} already downloaded")
        return
    subprocess.run(["kaggle", "datasets", "download", UD_DATASET, "-p", str(RAW_DIR), "--unzip"], check=True)


if __name__ == "__main__":
    download_urban_dictionary()
