"""Slang dictionaries: Urban Dictionary download and lookups, and the slang lexicon search uses.

uv run python -m vibecheck.slang.dictionaries            # download the Urban Dictionary dump (needs a Kaggle token)
uv run python -m vibecheck.slang.dictionaries --build    # slang_senses.parquet + common_words.txt
"""

import re
import subprocess
import sys
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

import pandas as pd
from wordfreq import zipf_frequency

from vibecheck.config import (
    COMMON_SHARE,
    COMMON_WORDS_PATH,
    EVERYDAY_ZIPF,
    PROCESSED_DIR,
    RAW_DIR,
    SENSE_BLOCK_WORDS,
    SENTENCES_PATH,
    SLANG_SENSES_PATH,
    UD_CSV_PATH,
    UD_DATASET,
    UD_DEFS_PER_TERM,
    UD_MIN_UPVOTE_RATIO,
    UD_MIN_UPVOTES,
    WIKTIONARY_SENSES_PATH,
    WIKTIONARY_SLANG_PATH,
)
from vibecheck.schema import SlangLexicon

WORD = re.compile(r"[a-z]+")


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


def words(text: str) -> list[str]:
    """Lowercase [a-z]+ words with apostrophes dropped, so "bussin'" and "BUSSIN" both give "bussin"."""
    return WORD.findall(text.lower().replace("'", "").replace("\u2019", ""))


def common_words(sentences: pd.DataFrame, share: float = COMMON_SHARE) -> set[str]:
    """Words in more than `share` of review sentences: never slang."""
    counts = Counter(w for text in sentences["text"] for w in set(words(text)))
    floor = share * len(sentences)
    return {w for w, n in counts.items() if n > floor}


def everyday_words(terms: Iterable[str], zipf: float = EVERYDAY_ZIPF) -> set[str]:
    """Terms common in general English ("homework", "gym"): never slang, even if rare in reviews."""
    return {t for t in terms if zipf_frequency(t, "en") >= zipf}


def _clean(sense: str) -> bool:
    """False for senses with sexual or profane words."""
    return not set(words(sense)) & SENSE_BLOCK_WORDS


def _one_word(terms: pd.Series) -> pd.Series:
    """Normalized term, or "" if it isn't a single word `spot_slang` could match."""
    joined = terms.astype(str).map(lambda t: " ".join(words(t)))
    return joined.where(~joined.str.contains(" "), "")


def _everyday_senses(everyday: pd.DataFrame, common: set[str]) -> pd.DataFrame:
    """Common words and two-word phrases that have a slang sense, with their plain senses as source "literal".

    expand() picks between them from the search's context, so "lit bars" gets "Exciting; fun." but "dimly lit"
    keeps "Illuminated.". Interjection senses ("Cool!") never describe a place and are left out.
    """
    n_words = everyday["term"].str.count(" ") + 1
    e = everyday[(everyday["term"].isin(common) & (n_words == 1)) | (n_words == 2)]
    e = e[(e["pos"] != "intj") & e["gloss"].map(_clean)]
    e = e[e.groupby("term")["slang"].transform("any")]
    source = e["slang"].map({True: "wiktionary", False: "literal"})
    return pd.DataFrame({"term": e["term"], "sense": e["gloss"], "source": source})


def build_slang_senses(
    wiki: pd.DataFrame,
    ud: pd.DataFrame,
    common: set[str],
    per_term: int = UD_DEFS_PER_TERM,
    everyday: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Wiktionary senses, else the top `per_term` UD definitions, per term; common words only via `everyday`.

    UD only fills terms Wiktionary lacks: its top "bae" is "Bacon And Eggs". `everyday` is wiktionary_senses.parquet.
    """
    w = pd.DataFrame({"term": _one_word(wiki["term"]), "sense": wiki["gloss"], "source": "wiktionary", "votes": 0.0})
    u = pd.DataFrame(
        {
            "term": _one_word(ud["word"]),
            "sense": ud["definition"].astype(str).str.replace(";;", " ").str.strip(),
            "source": "urban_dictionary",
            "votes": pd.to_numeric(ud["up_votes"]),
        }
    )
    u = u[(u["term"] != "") & ~u["term"].isin(set(w["term"]))]
    u = u.sort_values("votes", ascending=False, kind="stable").groupby("term").head(per_term)
    out = pd.concat([w, u], ignore_index=True)
    out = out.dropna(subset=["sense"])
    out = out[out["sense"].map(_clean)]
    out = out[(out["term"] != "") & ~out["term"].isin(common) & (out["sense"].str.strip() != "")]
    if everyday is not None:
        out = pd.concat([out, _everyday_senses(everyday, common)], ignore_index=True)
    out = out.drop_duplicates(["term", "sense"])
    return out.sort_values("term", kind="stable")[["term", "sense", "source"]].reset_index(drop=True)


def build_lexicon_files() -> None:
    """Write slang_senses.parquet and common_words.txt from the sentences and both dictionaries (~3 min)."""
    wiki, ud = pd.read_parquet(WIKTIONARY_SLANG_PATH), load_ud_definitions()
    common = common_words(pd.read_parquet(SENTENCES_PATH, columns=["text"]))
    common |= everyday_words(set(_one_word(wiki["term"])) | set(_one_word(ud["word"])))
    senses = build_slang_senses(wiki, ud, common, everyday=pd.read_parquet(WIKTIONARY_SENSES_PATH))
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    senses.to_parquet(SLANG_SENSES_PATH, index=False)
    COMMON_WORDS_PATH.write_text("\n".join(sorted(common)) + "\n", encoding="utf-8")
    by_source = senses["source"].value_counts().to_dict()
    print(f"{len(common):,} common words; {len(senses):,} senses for {senses['term'].nunique():,} terms {by_source}")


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
        build_lexicon_files()
    else:
        download_urban_dictionary()
