"""Review sentences and their lemmas. Every lemma in the project goes through `lemmatize`.

uv run python -m vibecheck.data.sentences [--force]    # sentences.parquet
"""

import functools
import sys
from pathlib import Path

import pandas as pd
import spacy
from tqdm import tqdm

from vibecheck.config import (
    BM25_PATH,
    EMBEDDINGS_PATH,
    REVIEWS_PATH,
    ROOT,
    SENTENCES_PATH,
    SENTIMENT_PATH,
    SPACY_MODEL,
)

SENTENCE_COLUMNS = ["sentence_id", "gmap_id", "text", "lemmas"]


@functools.cache
def load_nlp() -> spacy.Language:
    """spaCy without parser and NER (fast), with `senter` on so `doc.sents` still works."""
    nlp = spacy.load(SPACY_MODEL, exclude=["parser", "ner"])
    nlp.enable_pipe("senter")
    return nlp


def lemmatize(texts: list[str]) -> list[str]:
    """Space-joined lowercase lemmas of the alphabetic, non-stopword tokens of each text.

    Always uses load_nlp(), never a caller's model, so the index and the queries get the same lemmas.
    """
    nlp = load_nlp()
    with nlp.select_pipes(disable=["senter"]):  # lemmas don't need sentence splits
        docs = tqdm(nlp.pipe(texts, batch_size=256), total=len(texts), desc="lemmas", disable=len(texts) < 10_000)
        return [" ".join(t.lemma_.lower() for t in doc if t.is_alpha and not t.is_stop) for doc in docs]


def build_sentences(reviews: pd.DataFrame, nlp) -> pd.DataFrame:
    """One row per review sentence: sentence_id, gmap_id, text, lemmas.

    Rows sorted by gmap_id, review time (newest first), review row number, line, sentence position, so
    the same reviews always get the same sentence_ids. Fragments with no letters ("...") are dropped.
    `nlp` needs a senter pipe; if it's off (as in a plain spacy.load()), it's turned on just for this call.
    """
    if "senter" not in nlp.component_names:
        raise ValueError("nlp needs a senter pipe to split sentences (en_core_web_sm has one)")
    order = reviews.reset_index(drop=True).rename_axis("row").reset_index()
    order = order.sort_values(["gmap_id", "time", "row"], ascending=[True, False, True], kind="stable")
    # A line break always ends a sentence: spaCy often misses "...the wait.\n\nLil bloodies".
    lines = order.assign(text=order["text"].fillna("").map(str.splitlines)).explode("text").dropna(subset=["text"])
    rows = []
    was_off = "senter" in nlp.disabled  # a plain spacy.load() ships with senter off
    if was_off:
        nlp.enable_pipe("senter")
    try:
        with nlp.select_pipes(enable=["senter"]):  # splitting needs only senter: same sentences, ~25x faster
            docs = nlp.pipe(lines["text"], batch_size=256)
            for gmap_id, doc in zip(lines["gmap_id"], tqdm(docs, total=len(lines), desc="split"), strict=True):
                texts = (sent.text.strip() for sent in doc.sents)
                rows += [(gmap_id, text) for text in texts if any(c.isalpha() for c in text)]
    finally:
        if was_off:
            nlp.disable_pipe("senter")
    df = pd.DataFrame(rows, columns=["gmap_id", "text"])
    df.insert(0, "sentence_id", range(len(df)))
    df["lemmas"] = lemmatize(df["text"].tolist())
    return df[SENTENCE_COLUMNS]


def write_sentences(
    sentences: pd.DataFrame, path: Path, stale: tuple[Path, ...] = (BM25_PATH, EMBEDDINGS_PATH, SENTIMENT_PATH)
) -> list[Path]:
    """Save `sentences` to `path`. If it replaces different sentences, delete the `stale` files built from the old
    ones (their row i is the old sentence_id i) and return them, so the next `poe index` rebuilds them."""
    path.parent.mkdir(parents=True, exist_ok=True)
    changed = path.exists() and not pd.read_parquet(path).equals(sentences)
    removed = [f for f in stale if changed and f.exists()]
    for f in removed:
        f.unlink()
    partial = path.with_name(path.name + ".part")  # a crash never leaves a file the guard skips
    sentences.to_parquet(partial, index=False)
    partial.replace(path)
    return removed


if __name__ == "__main__":
    if SENTENCES_PATH.exists() and "--force" not in sys.argv:
        print(f"{SENTENCES_PATH.relative_to(ROOT)} already exists (--force rebuilds)")
        sys.exit()
    sentences = build_sentences(pd.read_parquet(REVIEWS_PATH, columns=["gmap_id", "time", "text"]), load_nlp())
    for f in write_sentences(sentences, SENTENCES_PATH):
        print(f"Deleted {f.relative_to(ROOT)}: it was built from the old sentences")
    print(f"Saved {len(sentences):,} sentences to {SENTENCES_PATH.relative_to(ROOT)}")
