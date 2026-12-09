"""Review sentences and their lemmas. Every lemma in the project goes through `lemmatize`.

uv run python -m vibecheck.data.sentences [--force]    # sentences.parquet (Task 5)
"""

import functools

import pandas as pd
import spacy

from vibecheck.config import SPACY_MODEL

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
    """Split reviews into sentences with ids and lemmas. Stub until Task 5."""
    return pd.DataFrame(columns=SENTENCE_COLUMNS)


if __name__ == "__main__":
    print("build_sentences is a stub until Task 5")
