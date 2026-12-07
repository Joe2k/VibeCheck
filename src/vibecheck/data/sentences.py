"""Review sentences and their lemmas. Every lemma in the project goes through `lemmatize`.

uv run python -m vibecheck.data.sentences [--force]    # sentences.parquet
"""

import functools
import sys

import pandas as pd
import spacy
from tqdm import tqdm

from vibecheck.config import REVIEWS_PATH, ROOT, SENTENCES_PATH, SPACY_MODEL

SENTENCE_COLUMNS = ["sentence_id", "gmap_id", "text", "lemmas"]


@functools.cache
def load_nlp() -> spacy.Language:
    """spaCy without parser and NER (fast), with `senter` on so `doc.sents` still works."""
    nlp = spacy.load(SPACY_MODEL, exclude=["parser", "ner"])
    nlp.enable_pipe("senter")
    return nlp


def lemmatize(texts: list[str]) -> list[str]:
    """Space-joined lowercase lemmas of the alphabetic, non-stopword tokens of each text."""
    return [" ".join(t.lemma_.lower() for t in doc if t.is_alpha and not t.is_stop) for doc in load_nlp().pipe(texts)]


def build_sentences(reviews: pd.DataFrame, nlp) -> pd.DataFrame:
    """One row per review sentence: sentence_id, gmap_id, text, lemmas.

    Rows sorted by gmap_id, review time (newest first), review row number, line, sentence position, so
    the same reviews always get the same sentence_ids. Fragments with no letters ("...") are dropped.
    Turns on `nlp`'s senter if it's off (as in a plain spacy.load()), like load_nlp() does.
    """
    order = reviews.reset_index(drop=True).rename_axis("row").reset_index()
    order = order.sort_values(["gmap_id", "time", "row"], ascending=[True, False, True], kind="stable")
    # A line break always ends a sentence: spaCy often misses "...the wait.\n\nLil bloodies".
    lines = order.assign(text=order["text"].fillna("").map(str.splitlines)).explode("text").dropna(subset=["text"])
    rows = []
    if "senter" in nlp.disabled:  # a plain spacy.load() ships with senter off
        nlp.enable_pipe("senter")
    with nlp.select_pipes(enable=["senter"]):  # splitting needs only senter: same sentences, ~25x faster
        docs = nlp.pipe(lines["text"], batch_size=256)
        for gmap_id, doc in zip(lines["gmap_id"], tqdm(docs, total=len(lines), desc="split"), strict=True):
            texts = (sent.text.strip() for sent in doc.sents)
            rows += [(gmap_id, text) for text in texts if any(c.isalpha() for c in text)]
    df = pd.DataFrame(rows, columns=["gmap_id", "text"])
    df.insert(0, "sentence_id", range(len(df)))
    df["lemmas"] = lemmatize(df["text"].tolist())
    return df[SENTENCE_COLUMNS]


if __name__ == "__main__":
    if SENTENCES_PATH.exists() and "--force" not in sys.argv:
        print(f"{SENTENCES_PATH.relative_to(ROOT)} already exists (--force rebuilds)")
        sys.exit()
    sentences = build_sentences(pd.read_parquet(REVIEWS_PATH, columns=["gmap_id", "time", "text"]), load_nlp())
    partial = SENTENCES_PATH.with_name(SENTENCES_PATH.name + ".part")  # a crash never leaves a file the guard skips
    sentences.to_parquet(partial, index=False)
    partial.replace(SENTENCES_PATH)
    print(f"Saved {len(sentences):,} sentences to {SENTENCES_PATH.relative_to(ROOT)}")
