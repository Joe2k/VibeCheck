"""Everything search needs, loaded once: sentences, places, embeddings, BM25, encoder, slang lexicon."""

import functools
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import pandas as pd

from vibecheck import config
from vibecheck.data.google_local import load_places
from vibecheck.features.embeddings import load_encoder
from vibecheck.schema import Encoder, PlaceCard, Result, SlangLexicon
from vibecheck.search.keyword import Bm25Index, load_bm25
from vibecheck.slang.dictionaries import load_common_words, load_lexicon


@dataclass(frozen=True, eq=False)  # eq=False: hashed by identity, never compares DataFrames
class SearchIndex:
    """The 8 parts of the index. Row i of `sentences` and `embeddings` is sentence_id i."""

    sentences: pd.DataFrame  # sentence_id, gmap_id, text, lemmas, label (positive/neutral/negative)
    places: pd.DataFrame  # sf_places.parquet columns, indexed by gmap_id
    embeddings: np.ndarray  # float16, L2-normalized
    bm25: Bm25Index | None
    encoder: Encoder
    lexicon: SlangLexicon
    common_words: frozenset[str]
    vibe_tags: dict[str, tuple[str, ...]]  # gmap_id -> phrases; {} if vibe_tags.parquet is missing


@dataclass(frozen=True)
class IndexPaths:
    """Every file load_index reads. vibe_tags is the only optional one."""

    sentences: Path = config.SENTENCES_PATH
    places: Path = config.PLACES_PATH
    embeddings: Path = config.EMBEDDINGS_PATH
    sentiment: Path = config.SENTIMENT_PATH
    bm25: Path = config.BM25_PATH
    slang_senses: Path = config.SLANG_SENSES_PATH
    common_words: Path = config.COMMON_WORDS_PATH
    vibe_tags: Path = config.VIBE_TAGS_PATH

    @classmethod
    def under(cls, folder: Path) -> "IndexPaths":
        """The same file names, in `folder` instead of data/processed."""
        return cls(**{f.name: folder / f.default.name for f in fields(cls)})

    def missing(self) -> list[Path]:
        """Required files that don't exist."""
        required = (getattr(self, f.name) for f in fields(self) if f.name != "vibe_tags")
        return [path for path in required if not path.exists()]


def load_sentences(paths: IndexPaths, n_embeddings: int) -> pd.DataFrame:
    """sentences.parquet plus each sentence's sentiment label, checked to line up with the embeddings."""
    sentences = pd.read_parquet(paths.sentences)
    labels = pd.read_parquet(paths.sentiment, columns=["sentence_id", "label"])
    ids = np.arange(len(sentences))
    if not np.array_equal(sentences["sentence_id"].to_numpy(), ids):
        raise ValueError(f"{paths.sentences.name}: sentence_id must be 0..n-1 in order")
    if not np.array_equal(labels["sentence_id"].to_numpy(), ids):
        raise ValueError(f"{paths.sentiment.name} doesn't match {paths.sentences.name}: rebuild it with --force")
    if n_embeddings != len(sentences):
        raise ValueError(f"{paths.embeddings.name} has {n_embeddings:,} rows for {len(sentences):,} sentences")
    return sentences.assign(label=labels["label"].to_numpy())


def load_vibe_tags(path: Path) -> dict[str, tuple[str, ...]]:
    """gmap_id -> vibe phrases, or {} if the file isn't built yet."""
    if not path.exists():
        return {}
    tags = pd.read_parquet(path, columns=["gmap_id", "phrases"])
    return {gmap_id: tuple(phrases) for gmap_id, phrases in tags.itertuples(index=False)}


@functools.cache
def load_index(paths: IndexPaths | None = None, encoder: Encoder = None) -> SearchIndex:
    """Load the index from data/processed (or `paths`). Checks every file before loading the ~420 MB encoder."""
    paths = paths or IndexPaths()
    if missing := paths.missing():
        names = ", ".join(p.name for p in missing)
        raise FileNotFoundError(
            f"Missing {names} in {missing[0].parent}: copy them from the team Drive folder, or run `uv run poe index`"
        )
    embeddings = np.load(paths.embeddings)
    return SearchIndex(
        sentences=load_sentences(paths, len(embeddings)),
        places=load_places(paths.places).set_index("gmap_id"),
        embeddings=embeddings,
        bm25=load_bm25(paths.bm25),
        encoder=encoder if encoder is not None else load_encoder(),
        lexicon=load_lexicon(paths.slang_senses),
        common_words=load_common_words(paths.common_words),
        vibe_tags=load_vibe_tags(paths.vibe_tags),
    )


def place_card(index: SearchIndex, result: Result) -> PlaceCard:
    """What the demo shows for one result: the place's details and its evidence sentences."""
    place = index.places.loc[result.gmap_id]
    categories = place["category"]
    price = place["price"]
    return PlaceCard(
        gmap_id=result.gmap_id,
        name=place["name"],
        category=categories[0] if len(categories) else "",
        price=price if isinstance(price, str) else None,
        rating=float(place["avg_rating"]),
        num_reviews=int(place["num_of_reviews"]),
        vibe_tags=index.vibe_tags.get(result.gmap_id, ()),
        evidence_texts=tuple(index.sentences["text"].iloc[list(result.evidence)]),
    )
