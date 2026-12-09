"""Lemmas and KeyBERT vibe phrases for a place's reviews (prototyped in notebook 04)."""

from collections.abc import Callable

import pandas as pd

from vibecheck.config import VIBE_DIVERSITY, VIBE_PHRASES_N, VIBE_SEED


def pick(places: pd.DataFrame, group: str, tag: str) -> pd.Series:
    """Most-reviewed place in `group` with Atmosphere `tag` (or without the tag if none has it)."""
    pool = places[places["group"] == group]
    tagged = pool[pool["atmosphere"].map(lambda tags: tag in tags)]
    return (tagged if len(tagged) else pool).sort_values("num_of_reviews", ascending=False).iloc[0]


def keywords(sent) -> list[str]:
    """Lowercased lemmas of content words: what BM25 will index."""
    return [t.lemma_.lower() for t in sent if t.is_alpha and not t.is_stop]


def candidate_phrases(texts: pd.Series, nlp) -> list[str]:
    """Adjective + noun phrases (1-3 words) from spaCy noun chunks."""
    found = set()
    for doc in nlp.pipe(texts):
        for chunk in doc.noun_chunks:
            words = [t for t in chunk if not (t.is_stop or t.is_punct or t.pos_ in ("DET", "PRON", "NUM"))]
            if 1 <= len(words) <= 3 and any(t.pos_ == "ADJ" for t in words):
                found.add(" ".join(t.lower_ for t in words))
    return sorted(found)


def vibe_phrases(texts: pd.Series, kw_model, nlp, n: int = VIBE_PHRASES_N) -> list[str]:
    """Top `n` diverse vibe phrases for one place's reviews."""
    found = kw_model.extract_keywords(
        " ".join(texts),
        candidates=candidate_phrases(texts, nlp),
        keyphrase_ngram_range=(1, 3),
        seed_keywords=VIBE_SEED,
        use_mmr=True,
        diversity=VIBE_DIVERSITY,
        top_n=n,
    )
    return [phrase for phrase, _ in found]


def build_vibe_tags(reviews: pd.DataFrame, extract: Callable[[list[str]], list[str]]) -> pd.DataFrame:
    """One row per place: gmap_id and up to 5 vibe phrases. Stub until Task 11."""
    return pd.DataFrame(columns=["gmap_id", "phrases"])


if __name__ == "__main__":
    print("build_vibe_tags is a stub until Task 11")
