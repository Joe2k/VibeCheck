"""Data passed between tracks (spec 5.3). All frozen; sequences are tuples."""

from dataclasses import dataclass
from typing import Any, Literal

# term -> [(sense, source), ...]; source is "wiktionary", "urban_dictionary", or "literal" for a plain sense of an
# everyday word ("lit" = "Illuminated.") that expand() weighs against its slang senses but never adds.
SlangLexicon = dict[str, list[tuple[str, str]]]
# A SentenceTransformer, or FakeEncoder in tests: .encode(texts, normalize_embeddings=True) -> np.ndarray.
Encoder = Any


@dataclass(frozen=True)
class SlangHit:
    """One slang word found in a query, and the dictionary sense chosen for it."""

    term: str
    meaning: str
    source: str


@dataclass(frozen=True)
class Expansion:
    """A query with plain words appended for its slang, plus the place type it asks for."""

    original: str
    expanded_text: str
    hits: tuple[SlangHit, ...]
    place_type: str | None


@dataclass(frozen=True)
class Result:
    """One place returned by search(), with the sentence ids that earned its score."""

    gmap_id: str
    score: float
    evidence: tuple[int, ...]
    slang: tuple[SlangHit, ...]


@dataclass(frozen=True)
class PlaceCard:
    """What the demo shows for one result."""

    gmap_id: str
    name: str
    category: str
    price: str | None
    rating: float
    num_reviews: int
    vibe_tags: tuple[str, ...]
    evidence_texts: tuple[str, ...]


@dataclass(frozen=True)
class GraderCard:
    """What the LLM grader sees for one place: no vibe tags, no system name."""

    gmap_id: str
    name: str
    category: str
    price: str | None
    sentences: tuple[str, ...]


@dataclass(frozen=True)
class SystemConfig:
    """Which query text a system searches with, which retrievers it merges, and whether a cross-encoder reranks."""

    query: Literal["original", "expanded", "rewritten"]
    retrievers: tuple[str, ...]
    rerank: bool = False
