"""Slang -> plain words, using only the dictionaries (no hand-written meanings), and place type."""

import re

from spacy.lang.en.stop_words import STOP_WORDS

from vibecheck.data.google_local import GROUP_PATTERNS
from vibecheck.schema import Encoder, Expansion, SlangHit, SlangLexicon

WORD = re.compile(r"[a-z]+")


def detect_place_type(query: str) -> str | None:
    """ "cafe", "restaurant" or "bar" if the query names one (whole words, in that order), else None."""
    for group, pattern in GROUP_PATTERNS.items():
        if pattern.search(query):
            return group
    return None


def spot_slang(lexicon: SlangLexicon, query: str, common: frozenset[str]) -> list[str]:
    """Lexicon terms in the query. Stub until Task 22: exact word matches, skipping common words."""
    words = dict.fromkeys(WORD.findall(query.lower()))
    return [w for w in words if w in lexicon and w not in common]


def choose_sense(encoder: Encoder, query: str, senses: list[tuple[str, str]]) -> tuple[str, str]:
    """The (sense, source) that fits the query best. Stub until Task 22: the first sense."""
    return senses[0]


def plain_words(sense: str) -> list[str]:
    """Words of a sense to add to the query. Stub until Task 22: its non-stopwords."""
    return [w for w in WORD.findall(sense.lower()) if w not in STOP_WORDS]


def expand(lexicon: SlangLexicon, encoder: Encoder, query: str, common: frozenset[str] = frozenset()) -> Expansion:
    """Append the plain words of each slang term's chosen sense to the query."""
    hits, added = [], []
    for term in spot_slang(lexicon, query, common):
        sense, source = choose_sense(encoder, query, lexicon[term])
        hits.append(SlangHit(term, sense, source))
        added += plain_words(sense)
    expanded = " ".join([query, *added]) if added else query
    return Expansion(query, expanded, tuple(hits), detect_place_type(query))
