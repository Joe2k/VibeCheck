"""Slang senses from English Wiktionary (kaikki.org extract), for looking up slang in queries.

    uv run python -m vibecheck.data.wiktionary

Downloads the 534 MB file to data/raw (resuming when the server stalls) and saves
data/processed/wiktionary_slang.parquet and wiktionary_senses.parquet. Skips what already exists.
"""

import re
from collections.abc import Iterable

import pandas as pd

from vibecheck.config import (
    BLOCK_TAGS,
    OLD_SENSE_TAGS,
    PROCESSED_DIR,
    RAW_WIKTIONARY_PATH,
    ROOT,
    SLANG_TAGS,
    WIKTIONARY_SENSES_PATH,
    WIKTIONARY_SLANG_PATH,
    WIKTIONARY_URL,
)
from vibecheck.io import download, iter_json_lines


def select_slang(records: Iterable[dict]) -> pd.DataFrame:
    """One row per slang sense: lowercased term, part of speech, definition.

    Spelling variants ("lowkey" -> "low-key", "slaps" -> "slap") get their target's slang senses.
    """
    rows, variants = [], set()
    for entry in records:
        if entry.get("lang_code") != "en" or entry.get("pos") == "name":
            continue
        term = entry["word"].lower()
        for sense in entry.get("senses", []):
            for target in sense.get("alt_of", []) + sense.get("form_of", []):
                variants.add((term, target["word"].lower()))
            tags = set(sense.get("tags", []))
            if tags & SLANG_TAGS and not tags & BLOCK_TAGS and sense.get("glosses"):
                rows.append({"term": term, "pos": entry["pos"], "gloss": sense["glosses"][-1]})
    slang = pd.DataFrame(rows, columns=["term", "pos", "gloss"])
    links = pd.DataFrame(sorted(variants), columns=["variant", "term"])
    inherited = links.merge(slang, on="term").drop(columns="term").rename(columns={"variant": "term"})
    return pd.concat([slang, inherited], ignore_index=True).drop_duplicates(ignore_index=True)


def _term(word: str) -> str:
    """Lowercase words joined by spaces, so "Low-key" and "low key" are the same term."""
    return " ".join(re.findall(r"[a-z]+", word.lower().replace("'", "")))


def select_senses(records: Iterable[dict]) -> pd.DataFrame:
    """Every current sense of every term that has a slang sense: term, pos, gloss, slang.

    Only a "slang" tag counts: everyday words also have loose "informal" senses ("tasty" = "Something tasty",
    "cap" = "A cappuccino") that hurt search when added, so those sit with the plain senses.

    Skips dated or rare senses and "plural of"-style ones. Spelling variants ("vibes" -> "vibe") inherit their
    target's slang senses, as in select_slang(), but not its plain ones.
    """
    rows, variants = [], set()
    for entry in records:
        if entry.get("lang_code") != "en" or entry.get("pos") == "name":
            continue
        term = _term(entry["word"])
        for sense in entry.get("senses", []):
            links = sense.get("alt_of", []) + sense.get("form_of", [])
            variants.update((term, _term(target["word"])) for target in links)
            tags = set(sense.get("tags", []))
            if links or not sense.get("glosses") or tags & (BLOCK_TAGS | OLD_SENSE_TAGS):
                continue
            rows.append((term, entry["pos"], sense["glosses"][-1], "slang" in tags))
    senses = pd.DataFrame(rows, columns=["term", "pos", "gloss", "slang"])
    links = pd.DataFrame(sorted(variants), columns=["variant", "term"])
    inherited = links.merge(senses[senses["slang"]], on="term").drop(columns="term").rename(columns={"variant": "term"})
    out = pd.concat([senses, inherited], ignore_index=True).drop_duplicates(["term", "gloss"], ignore_index=True)
    return out[out.groupby("term")["slang"].transform("any")].reset_index(drop=True)


def build_wiktionary_slang() -> pd.DataFrame:
    """Read Wiktionary line by line, keep slang senses, and save wiktionary_slang.parquet."""
    source = RAW_WIKTIONARY_PATH if RAW_WIKTIONARY_PATH.exists() else WIKTIONARY_URL
    slang = select_slang(iter_json_lines(source))
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    slang.to_parquet(WIKTIONARY_SLANG_PATH, index=False)
    n_terms = slang["term"].nunique()
    print(f"Saved {len(slang):,} slang senses for {n_terms:,} terms to {WIKTIONARY_SLANG_PATH.relative_to(ROOT)}")
    return slang


def build_wiktionary_senses() -> pd.DataFrame:
    """Read Wiktionary line by line and save wiktionary_senses.parquet (~15 s from the downloaded file)."""
    source = RAW_WIKTIONARY_PATH if RAW_WIKTIONARY_PATH.exists() else WIKTIONARY_URL
    senses = select_senses(iter_json_lines(source))
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    senses.to_parquet(WIKTIONARY_SENSES_PATH, index=False)
    print(f"Saved {len(senses):,} senses of {senses['term'].nunique():,} slang terms")
    return senses


if __name__ == "__main__":
    builds = [(WIKTIONARY_SLANG_PATH, build_wiktionary_slang), (WIKTIONARY_SENSES_PATH, build_wiktionary_senses)]
    for path, build in builds:
        if path.exists():
            print(f"{path.relative_to(ROOT)} already exists")
        else:
            download(WIKTIONARY_URL, RAW_WIKTIONARY_PATH)
            build()
