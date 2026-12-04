"""Everything search needs, loaded once: sentences, places, embeddings, BM25, encoder, slang lexicon."""

import functools
from dataclasses import dataclass

import numpy as np
import pandas as pd

from vibecheck.data.sentences import SENTENCE_COLUMNS
from vibecheck.schema import Encoder, PlaceCard, Result, SlangLexicon
from vibecheck.search.keyword import Bm25Index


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


@functools.cache
def load_index() -> SearchIndex:
    """Load the real index from data/processed. Stub until Task 15: an empty index."""
    return SearchIndex(
        sentences=pd.DataFrame(columns=[*SENTENCE_COLUMNS, "label"]),
        places=pd.DataFrame(index=pd.Index([], name="gmap_id")),
        embeddings=np.zeros((0, 0), dtype=np.float16),
        bm25=None,
        encoder=None,
        lexicon={},
        common_words=frozenset(),
        vibe_tags={},
    )


def place_card(index: SearchIndex, result: Result) -> PlaceCard:
    """What the demo shows for one result. Stub until Task 15."""
    return PlaceCard(result.gmap_id, "", "", None, 0.0, 0, (), ())
