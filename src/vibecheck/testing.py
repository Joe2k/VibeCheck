"""A tiny fake world for tests, notebooks and the demo: 6 places, 16 sentences, 5 searches.

Small enough to live in git, so nothing here needs the real data files.
"""

import re
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from vibecheck.data.sentences import lemmatize
from vibecheck.evaluation.test_set import TEST_SET_COLUMNS
from vibecheck.search.index import IndexPaths, SearchIndex
from vibecheck.search.keyword import build_bm25, save_bm25

# Same columns as sf_places.parquet (the ones search uses).
PLACES = pd.DataFrame(
    [
        ("p_cozy", "Cozy Corner Cafe", "cafe", ["Cafe"], "$", 4.6, 120),
        ("p_study", "Quiet Study Coffee", "cafe", ["Coffee shop"], "$$", 4.4, 80),
        ("p_fancy", "Gilded Steakhouse", "restaurant", ["Steak house"], "$$$$", 4.7, 300),
        ("p_taco", "Taco Corner", "restaurant", ["Mexican restaurant"], "$", 4.2, 200),
        ("p_dive", "Rusty Anchor Dive", "bar", ["Bar"], "$", 4.0, 90),
        ("p_lounge", "Velvet Lounge", "bar", ["Lounge"], "$$$", 4.5, 150),
    ],
    columns=["gmap_id", "name", "group", "category", "price", "avg_rating", "num_of_reviews"],
)

# (gmap_id, text, sentiment). sentence_id is the row number.
SENTENCES = [
    ("p_cozy", "Super cozy spot with comfy couches.", "positive"),
    ("p_cozy", "Not cozy at all on weekends, way too loud.", "negative"),
    ("p_cozy", "Good coffee and warm light.", "positive"),
    ("p_study", "Perfect quiet place to study for hours.", "positive"),
    ("p_study", "Calm and peaceful in the morning.", "positive"),
    ("p_study", "Coffee is okay.", "neutral"),
    ("p_fancy", "Very upscale and elegant dinner spot.", "positive"),
    ("p_fancy", "Fancy but worth every penny.", "positive"),
    ("p_fancy", "The steak was excellent.", "positive"),
    ("p_taco", "The tacos are delicious.", "positive"),
    ("p_taco", "Tasty food, packed at lunch.", "positive"),
    ("p_taco", "Service was slow.", "negative"),
    ("p_dive", "Cheap drinks and loud music.", "neutral"),
    ("p_dive", "Lively crowd on Fridays.", "positive"),
    ("p_lounge", "Classy cocktails in a fancy lounge.", "positive"),
    ("p_lounge", "Quiet corners for a date.", "positive"),
]

LEXICON = {
    "boujee": [("Fancy, upscale and luxurious.", "urban_dictionary")],
    "slaps": [("Makeup; cosmetics.", "wiktionary"), ("To be excellent.", "wiktionary")],
    "lowkey": [("Quiet and understated.", "wiktionary")],
    "bussin": [("Delicious, tasty.", "wiktionary")],
    "grind": [("To study or work hard for a long time.", "urban_dictionary")],
    "toffee": [("A chewy sweet.", "wiktionary")],
    "quiet": [("Secret.", "wiktionary")],
}
# "quiet" and "coffee" are here on purpose: expand() has to skip common words even when the lexicon has them.
COMMON_WORDS = frozenset({"quiet", "coffee", "good", "place", "spot"})

TEST_SET = pd.DataFrame(
    [
        ("q001", "boujee dinner spot", "an upscale, fancy restaurant for dinner", "slang", "practice", "hand"),
        ("q002", "cozy cafe", "a cozy, comfortable cafe", "plain", "practice", "hand"),
        ("q003", "quiet place to study", "a quiet place to study", "plain", "test", "hand"),
        ("q004", "burger that slaps", "a place with excellent burgers", "slang", "test", "hand"),
        ("q005", "loud bar", "a loud, lively bar", "plain", "test", "hand"),
    ],
    columns=TEST_SET_COLUMNS,
)

GRADES = pd.DataFrame(
    [
        ("q001", "p_fancy", 3),
        ("q001", "p_lounge", 2),
        ("q001", "p_taco", 0),
        ("q002", "p_cozy", 3),
        ("q002", "p_study", 1),
        ("q003", "p_study", 3),
        ("q003", "p_lounge", 1),
        ("q004", "p_fancy", 2),
        ("q004", "p_taco", 1),
        ("q005", "p_dive", 3),
        ("q005", "p_lounge", 1),
    ],
    columns=["query_id", "gmap_id", "grade"],
)

# Dims 0-5. Slang words are left out on purpose: like the real model, the fake one doesn't get slang.
CONCEPTS = [
    {"fancy", "upscale", "elegant", "classy", "luxurious"},
    {"quiet", "calm", "study", "understated", "peaceful"},
    {"cozy", "comfy", "comfortable", "couch", "couches", "warm"},
    {"delicious", "tasty", "excellent", "tacos", "burger", "steak"},
    {"loud", "noisy", "lively", "packed"},
    {"makeup", "cosmetics"},
]
DIMS = 8


class FakeEncoder:
    """Bag of concepts in 8 dims. A plain class (not a dataclass) so it stays hashable for load_index's cache."""

    def encode(self, texts: list[str], normalize_embeddings: bool = True) -> np.ndarray:
        """One float32 row per text: +1 on a word's concept dim, +0.1 on dim 6 or 7 for any other word."""
        vecs = np.zeros((len(texts), DIMS), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z]+", text.lower()):
                dim = next((i for i, words in enumerate(CONCEPTS) if word in words), None)
                if dim is None:
                    vecs[row, 6 + len(word) % 2] += 0.1
                else:
                    vecs[row, dim] += 1.0
        if normalize_embeddings:
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            vecs = np.divide(vecs, norms, out=np.zeros_like(vecs), where=norms > 0)
        return vecs


class FakeCrossEncoder:
    """Scores a (query, sentence) pair as the cosine of their FakeEncoder vectors: in [0, 1], like the real one."""

    def predict(self, pairs: list[tuple[str, str]], batch_size: int = 32) -> np.ndarray:
        """One score per pair."""
        if not pairs:
            return np.zeros(0, dtype=np.float32)
        queries, sentences = zip(*pairs, strict=True)
        encoder = FakeEncoder()
        return (encoder.encode(list(queries)) * encoder.encode(list(sentences))).sum(axis=1)


def fake_index() -> SearchIndex:
    """The fake world as a SearchIndex."""
    gmap_ids, texts, labels = zip(*SENTENCES, strict=True)
    sentences = pd.DataFrame(
        {
            "sentence_id": range(len(texts)),
            "gmap_id": gmap_ids,
            "text": texts,
            "lemmas": lemmatize(list(texts)),
            "label": labels,
        }
    )
    encoder = FakeEncoder()
    return SearchIndex(
        sentences=sentences,
        places=PLACES.set_index("gmap_id"),
        embeddings=encoder.encode(list(texts)).astype(np.float16),
        bm25=build_bm25(sentences),
        encoder=encoder,
        lexicon={term: list(senses) for term, senses in LEXICON.items()},
        common_words=COMMON_WORDS,
        vibe_tags={},
    )


VIBE_TAGS = {"p_cozy": ("comfy couches", "warm light"), "p_dive": ("cheap drinks",)}


def write_fixture_files(folder: Path, skip: Iterable[str] = ()) -> IndexPaths:
    """Save the fake world as the real index files in `folder`, leaving out the IndexPaths fields in `skip`."""
    paths, index = IndexPaths.under(folder), fake_index()
    sentences = index.sentences
    writers = {
        "sentences": lambda p: sentences.drop(columns="label").to_parquet(p, index=False),
        "places": lambda p: PLACES.assign(MISC=None).to_parquet(p, index=False),
        "embeddings": lambda p: np.save(p, index.embeddings),
        "sentiment": lambda p: sentences[["sentence_id", "label"]].to_parquet(p, index=False),
        "bm25": lambda p: save_bm25(build_bm25(sentences), p),
        "slang_senses": lambda p: pd.DataFrame(
            [(term, sense, source) for term, senses in LEXICON.items() for sense, source in senses],
            columns=["term", "sense", "source"],
        ).to_parquet(p, index=False),
        "common_words": lambda p: p.write_text("\n".join(sorted(COMMON_WORDS)) + "\n", encoding="utf-8"),
        "vibe_tags": lambda p: pd.DataFrame(
            {"gmap_id": list(VIBE_TAGS), "phrases": [list(t) for t in VIBE_TAGS.values()]}
        ).to_parquet(p, index=False),
    }
    folder.mkdir(parents=True, exist_ok=True)
    for name, write in writers.items():
        if name not in skip:
            write(getattr(paths, name))
    return paths
