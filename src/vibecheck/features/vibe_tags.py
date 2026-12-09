"""Lemmas and KeyBERT vibe phrases for a place's reviews (prototyped in notebook 04)."""

import sys
from collections.abc import Callable
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from vibecheck.config import (
    MODELS,
    REVIEWS_PATH,
    SPACY_MODEL,
    VIBE_DIVERSITY,
    VIBE_MAX_REVIEWS,
    VIBE_PHRASES_N,
    VIBE_SEED,
    VIBE_TAGS_PATH,
)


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
    """One row per place (sorted by gmap_id): gmap_id and up to VIBE_PHRASES_N vibe phrases.

    Blank/NaN texts are dropped, then only the newest VIBE_MAX_REVIEWS go to `extract` (file order if no
    `time` column). A place with no usable text gets no row.
    """
    usable = reviews["text"].map(lambda t: isinstance(t, str) and t.strip() != "").astype(bool)
    reviews = reviews[usable]
    if "time" in reviews:
        reviews = reviews.sort_values("time", ascending=False, kind="stable")
    groups = reviews.groupby("gmap_id")["text"]
    rows = [
        (gid, list(extract(texts.head(VIBE_MAX_REVIEWS).tolist()))[:VIBE_PHRASES_N])
        for gid, texts in tqdm(groups, total=groups.ngroups, desc="vibe tags")
    ]
    return pd.DataFrame(rows, columns=["gmap_id", "phrases"])


def run_job(in_path: Path, out_path: Path, force: bool = False, extract=None) -> str:
    """Build vibe tags from the reviews parquet unless `out_path` exists; returns what it did."""
    if out_path.exists() and not force:
        return f"{out_path} exists; pass --force to rebuild"
    if not in_path.exists():
        raise FileNotFoundError(f"{in_path} not found: copy it from the team Drive folder")
    if extract is None:  # models load here, never at import time
        import spacy
        from keybert import KeyBERT
        from sentence_transformers import SentenceTransformer

        kw_model = KeyBERT(model=SentenceTransformer(MODELS["encoder"]))
        nlp = spacy.load(SPACY_MODEL, exclude=["ner"])

        def extract(texts):
            return vibe_phrases(pd.Series(texts), kw_model, nlp)

    tags = build_vibe_tags(pd.read_parquet(in_path), extract)
    part = out_path.with_name(out_path.name + ".part")
    tags.to_parquet(part)
    part.replace(out_path)
    return f"wrote {len(tags)} places to {out_path}"


if __name__ == "__main__":
    print(run_job(REVIEWS_PATH, VIBE_TAGS_PATH, force="--force" in sys.argv[1:]))
