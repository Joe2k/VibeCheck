"""Slang -> plain words, using only the dictionaries (no hand-written meanings), and place type."""

import re
from string import ascii_lowercase

import numpy as np
from spacy.lang.en.stop_words import STOP_WORDS

from vibecheck.config import CATEGORY_KEYWORDS, FILLER_WORDS, FUZZY_MIN_LEN, PLAIN_WORDS_KEPT, SENSE_ANCHOR
from vibecheck.data.sentences import lemmatize
from vibecheck.schema import Encoder, Expansion, SlangHit, SlangLexicon

WORD = re.compile(r"[a-z]+")


def words(text: str) -> list[str]:
    """Lowercase [a-z]+ words with apostrophes dropped, so "bussin'" and "BUSSIN" both give "bussin"."""
    return WORD.findall(text.lower().replace("'", "").replace("\u2019", ""))


def _plural_pattern(words: list[str]) -> re.Pattern:
    """Whole-word, case-insensitive match for `words` or their plurals ("bars", "cafes", "bakeries")."""
    forms = [re.escape(w[:-1]) + "(?:y|ies)" if w.endswith("y") else re.escape(w) + "(?:e?s)?" for w in words]
    return re.compile(r"\b(?:" + "|".join(forms) + r")\b", re.IGNORECASE)


PLACE_TYPE_PATTERNS = {group: _plural_pattern(words) for group, words in CATEGORY_KEYWORDS.items()}


def detect_place_type(query: str) -> str | None:
    """ "cafe", "restaurant" or "bar" if the query names one (first match in that order), else None."""
    for group, pattern in PLACE_TYPE_PATTERNS.items():
        if pattern.search(query):
            return group
    return None


def _skip(word: str, common: frozenset[str]) -> bool:
    """Stopwords, place-type words and common words are never slang."""
    return word in STOP_WORDS or word in common or any(p.fullmatch(word) for p in PLACE_TYPE_PATTERNS.values())


def _edits1(word: str) -> set[str]:
    """Every string one insertion, deletion or substitution away from `word`."""
    splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
    deletes = {a + b[1:] for a, b in splits if b}
    swaps = {a + c + b[1:] for a, b in splits if b for c in ascii_lowercase}
    inserts = {a + c + b for a, b in splits for c in ascii_lowercase}
    return deletes | swaps | inserts


def _match(lexicon: SlangLexicon, word: str) -> str | None:
    """The lexicon term for `word`: exact, or within edit distance 1 if it has 5+ letters."""
    if word in lexicon:
        return word
    if len(word) < FUZZY_MIN_LEN:
        return None
    near = sorted(t for t in _edits1(word) if t in lexicon)
    return near[0] if near else None


def spot_slang(lexicon: SlangLexicon, query: str, common: frozenset[str]) -> list[str]:
    """Lexicon terms in the query, two-word phrases first, in query order."""
    tokens, found, i = words(query), [], 0
    while i < len(tokens):
        pair = tokens[i : i + 2]
        if len(pair) == 2 and not all(w in common or w in STOP_WORDS for w in pair) and " ".join(pair) in lexicon:
            found.append(" ".join(pair))
            i += 2
            continue
        term = None if _skip(tokens[i], common) else _match(lexicon, tokens[i])
        if term and term not in common:
            found.append(term)
        i += 1
    return list(dict.fromkeys(found))


def choose_sense(encoder: Encoder, query: str, senses: list[tuple[str, str]]) -> tuple[str, str]:
    """The (sense, source) that reads most like a place review (cosine to SENSE_ANCHOR)."""
    if len(senses) == 1 or encoder is None:
        return senses[0]
    vecs = encoder.encode([SENSE_ANCHOR] + [sense for sense, _ in senses], normalize_embeddings=True)
    return senses[int(np.argmax(vecs[1:] @ vecs[0]))]


def plain_words(sense: str) -> list[str]:
    """The sense's content-word lemmas, minus filler, unique, at most PLAIN_WORDS_KEPT."""
    kept = [w for w in lemmatize([sense])[0].split() if w not in FILLER_WORDS]
    return list(dict.fromkeys(kept))[:PLAIN_WORDS_KEPT]


def expand(lexicon: SlangLexicon, encoder: Encoder, query: str, common: frozenset[str] = frozenset()) -> Expansion:
    """Append the plain words of each slang term's chosen sense to the query."""
    hits = tuple(SlangHit(t, *choose_sense(encoder, query, lexicon[t])) for t in spot_slang(lexicon, query, common))
    return Expansion(query, expanded_text(query, hits), hits, detect_place_type(query))


def expanded_text(query: str, hits: tuple[SlangHit, ...]) -> str:
    """The query plus the plain words of each hit's sense."""
    return " ".join([query, *(w for h in hits for w in plain_words(h.meaning))])
