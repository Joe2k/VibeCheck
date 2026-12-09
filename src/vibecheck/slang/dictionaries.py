"""Slang dictionaries: Urban Dictionary download and lookups, and the slang lexicon search uses.

uv run python -m vibecheck.slang.dictionaries            # download the Urban Dictionary dump (needs a Kaggle token)
uv run python -m vibecheck.slang.dictionaries --build    # slang_senses.parquet + common_words.txt (Task 20)
"""

import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from vibecheck.config import (
    COMMON_SHARE,
    COMMON_WORDS_PATH,
    RAW_DIR,
    SLANG_SENSES_PATH,
    UD_CSV_PATH,
    UD_DATASET,
    UD_DEFS_PER_TERM,
    UD_MIN_UPVOTE_RATIO,
    UD_MIN_UPVOTES,
)
from vibecheck.schema import SlangLexicon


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


def common_words(sentences: pd.DataFrame, share: float = COMMON_SHARE) -> set[str]:
    """Words in more than `share` of review sentences: never slang. Stub until Task 20."""
    return set()


def build_slang_senses(
    wiki: pd.DataFrame, ud: pd.DataFrame, common: set[str], per_term: int = UD_DEFS_PER_TERM
) -> pd.DataFrame:
    """All Wiktionary senses + the top `per_term` UD definitions per term. Stub until Task 20."""
    return pd.DataFrame(columns=["term", "sense", "source"])


def load_lexicon(path: Path = SLANG_SENSES_PATH) -> SlangLexicon:
    """term -> [(sense, source), ...], in file order."""
    lexicon: SlangLexicon = {}
    for term, sense, source in pd.read_parquet(path, columns=["term", "sense", "source"]).itertuples(index=False):
        lexicon.setdefault(term, []).append((sense, source))
    return lexicon


def load_common_words(path: Path = COMMON_WORDS_PATH) -> frozenset[str]:
    """One word per line."""
    return frozenset(line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


if __name__ == "__main__":
    if "--build" in sys.argv:
        print("build_slang_senses is a stub until Task 20")
    else:
        download_urban_dictionary()
