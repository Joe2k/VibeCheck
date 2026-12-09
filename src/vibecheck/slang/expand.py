"""Slang -> plain words, using only the dictionaries (no hand-written meanings), and place type."""

import re
from collections.abc import Callable
from string import ascii_lowercase

import numpy as np
from spacy.lang.en.stop_words import STOP_WORDS
from wordfreq import zipf_frequency

from vibecheck.config import (
    CATEGORY_KEYWORDS,
    FILLER_WORDS,
    FUZZY_MIN_LEN,
    MIN_CONTEXTS,
    PLAIN_WORDS_KEPT,
    REAL_WORD_ZIPF,
    SENSE_ANCHOR,
    SENSE_ANCHOR_WEIGHT,
)
from vibecheck.data.sentences import lemmatize, load_nlp
from vibecheck.schema import Encoder, Expansion, SlangHit, SlangLexicon

WORD = re.compile(r"[a-z]+")
CONTRACTION = re.compile(r"[a-z]+['\u2019][a-z]+")  # "he's", "I'd": spaCy lemmas "s", "d"
# Articles, "and"/"or" and prepositions: a phrase with one of these is never slang ("a bomb", "coffee and", "go on").
LINKING_WORDS = {"a", "an", "the", "and", "or", "but", "of", "on", "in", "at", "to", "for", "with", "by", "from", "up"}
UNIT = re.compile(r"[a-z]+(?:'+[a-z]+)*")  # one words() word as typed: "that's" -> "thats"
VERB_SENSE = re.compile(r"to\s+(?!(?:a|an|the)\b)", re.IGNORECASE)  # "To eat.", not "To a great degree."
PERSON_SENSE = re.compile(r"(?:an?\s+(?:\w+\s+)?person|someone|somebody|one,?\s+(?:who|whose|that))\b", re.IGNORECASE)
NEGATION = re.compile(r"\b(?:without|not|rather than|except)\b", re.IGNORECASE)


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


def _skip(word: str, lemma: str, contractions: set[str]) -> bool:
    """Stopwords, contractions ("he's", "isnt" -> "not"), single letters and place-type words are never slang."""
    return (
        len(word) == 1
        or len(lemma) == 1  # "thats" -> "s"
        or word in contractions
        or word in STOP_WORDS
        or lemma in STOP_WORDS
        or any(p.fullmatch(word) for p in PLACE_TYPE_PATTERNS.values())
    )


def _usable(lexicon: SlangLexicon, term: str, common: frozenset[str]) -> bool:
    """In the lexicon, and if it's a common word, with plain senses to weigh it against ("lit" yes, "quiet" no)."""
    senses = lexicon.get(term, ())
    return bool(senses) and (term not in common or any(source == "literal" for _, source in senses))


def _curated(lexicon: SlangLexicon, term: str) -> bool:
    return any(source == "wiktionary" for _, source in lexicon.get(term, ()))


def _phrase_ok(lexicon: SlangLexicon, phrase: str, pair: list[str]) -> bool:
    """A two-word term counts if neither word is a stopword, or if it has a Wiktionary slang sense, one word is
    a real word and the stopword isn't a little linking word: "go crazy" and "go hard" yes; "go on", "a bomb",
    "coffee and" no."""
    stops = [w for w in pair if w in STOP_WORDS]
    if not stops:
        return True
    return _curated(lexicon, phrase) and len(stops) == 1 and stops[0] not in LINKING_WORDS


def _edits1(word: str) -> set[str]:
    """Every string one insertion, deletion or substitution away from `word`."""
    splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
    deletes = {a + b[1:] for a, b in splits if b}
    swaps = {a + c + b[1:] for a, b in splits if b for c in ascii_lowercase}
    inserts = {a + c + b for a, b in splits for c in ascii_lowercase}
    return deletes | swaps | inserts


def _match(lexicon: SlangLexicon, word: str, lemma: str, common: frozenset[str]) -> str | None:
    """The lexicon term for `word`: itself, its base form, or its dropped-g form ("poppin" -> "popping"), the
    first with a Wiktionary sense winning. Else, for a 5+ letter word that isn't real English or a common review
    word, the nearest term within edit distance 1 ("boujie" -> "boujee", never "hangouts" or "birria")."""
    forms = [word, lemma] + ([word + "g"] if word.endswith("in") else [])
    found = [f for f in dict.fromkeys(forms) if _usable(lexicon, f, common)]
    curated = [f for f in found if _curated(lexicon, f)]
    if found:
        return (curated or found)[0]
    real = max(zipf_frequency(word, "en"), zipf_frequency(lemma, "en")) >= REAL_WORD_ZIPF
    if real or word in common or lemma in common or len(word) < FUZZY_MIN_LEN:
        return None
    near = sorted(t for t in _edits1(word) if t not in common and t in lexicon)
    return near[0] if near else None


def _spans(lexicon: SlangLexicon, query: str, common: frozenset[str]) -> tuple[list[str], list[tuple[str, int]]]:
    """The query's words, and (term, index of its last word) for each lexicon term in it, two-word phrases first
    (by spelling or base form), in query order."""
    tokens = words(query)
    contractions = set(words(" ".join(CONTRACTION.findall(query.lower()))))
    lemmas = [lemma or token for token, lemma in zip(tokens, lemmatize(tokens), strict=True)] if tokens else []
    found, i = [], 0
    while i < len(tokens):
        pairs = dict.fromkeys([" ".join(tokens[i : i + 2]), " ".join(lemmas[i : i + 2])])
        phrase = next((p for p in pairs if p.count(" ") == 1 and _usable(lexicon, p, common)), None)
        if phrase and _phrase_ok(lexicon, phrase, tokens[i : i + 2]):
            found.append((phrase, i + 1))
            i += 2
            continue
        term = None if _skip(tokens[i], lemmas[i], contractions) else _match(lexicon, tokens[i], lemmas[i], common)
        if term:
            found.append((term, i))
        i += 1
    return tokens, found


def spot_slang(lexicon: SlangLexicon, query: str, common: frozenset[str]) -> list[str]:
    """Lexicon terms in the query, two-word phrases first (by spelling or base form), in query order."""
    return list(dict.fromkeys(term for term, _ in _spans(lexicon, query, common)[1]))


def _tags(query: str) -> list[str]:
    """spaCy's part of speech for each of the query's words(), tagged from the search as typed, so "that's fire"
    reads as "that is fire" (fire: noun), not "thats fire" (fire: verb)."""
    text = query.lower().replace("\u2019", "'")
    doc = load_nlp()(text)
    token_at = {i: t for t in doc for i in range(t.idx, t.idx + len(t))}
    return [token_at[m.start()].pos_ for m in UNIT.finditer(text)]


def _fits(sense: str, pos: str, before_noun: bool) -> bool:
    """Whether a sense fits how the query uses the word. Right before a noun ("boujee brunch", "lit bars") the word
    describes it, so "To ..." and "A person who ..." senses don't fit; verb senses need the word used as a verb."""
    if VERB_SENSE.match(sense):
        return pos == "VERB" and not before_noun
    if PERSON_SENSE.match(sense):
        return pos in ("NOUN", "PROPN") and not before_noun
    return True


def choose_sense(
    encoder: Encoder, query: str, senses: list[tuple[str, str]], contexts: np.ndarray | None = None
) -> tuple[str, str]:
    """The (sense, source) that best fits a place review (cosine to SENSE_ANCHOR) plus, when given, the review
    sentences that use the word in a context like the query's (mean cosine to `contexts`, which then outweighs the
    anchor): a Lesk-style choice.
    The query itself isn't scored: the encoder doesn't know slang, so it matched spellings ("slaps" -> slap bass).
    """
    if len(senses) == 1 or encoder is None:
        return senses[0]
    vecs = encoder.encode([SENSE_ANCHOR] + [sense for sense, _ in senses], normalize_embeddings=True)
    scores = vecs[1:] @ vecs[0]
    if contexts is not None and len(contexts) >= MIN_CONTEXTS:
        scores = SENSE_ANCHOR_WEIGHT * scores + (vecs[1:] @ np.asarray(contexts, dtype=np.float32).T).mean(axis=1)
    return senses[int(np.argmax(scores))]


def plain_words(sense: str) -> list[str]:
    """The sense's content-word lemmas up to a negation ("Fancy, without snobbery" -> fancy), minus filler, unique,
    at most PLAIN_WORDS_KEPT."""
    kept = [w for w in lemmatize([NEGATION.split(sense)[0]])[0].split() if w not in FILLER_WORDS]
    return list(dict.fromkeys(kept))[:PLAIN_WORDS_KEPT]


def expand(
    lexicon: SlangLexicon,
    encoder: Encoder,
    query: str,
    common: frozenset[str] = frozenset(),
    contexts: Callable[[str, str], np.ndarray | None] | None = None,
) -> Expansion:
    """Append the plain words of each slang term's chosen sense to the query.

    `contexts(term, rest)` gives unit vectors of review sentences that use the term, closest to `rest`: the
    search without its slang words (the encoder doesn't know slang, so "lit" would pull in lighting). A term whose
    chosen sense is a plain one ("dimly lit") or adds no new word ("trendy" = "A trendy person.") isn't a hit. Only
    senses that fit the word's part of speech in the query compete (see _fits).
    """
    have = set(lemmatize([query])[0].split()) | set(words(query))
    tokens, spans = _spans(lexicon, query, common)
    tags = _tags(query) if tokens else []
    typed = {i for term, last in spans for i in range(last - term.count(" "), last + 1)}
    rest = " ".join(t for i, t in enumerate(tokens) if i not in typed) or query
    hits, seen = [], set()
    for term, last in spans:
        if term in seen:
            continue
        seen.add(term)
        before_noun = last + 1 < len(tags) and tags[last + 1] in ("NOUN", "PROPN")
        head = tags[last - term.count(" ")]  # a phrase's first word: "go" in "go hard" is the verb
        senses = [s for s in lexicon[term] if _fits(s[0], head, before_noun)] or lexicon[term]
        sense, source = choose_sense(encoder, query, senses, contexts(term, rest) if contexts else None)
        if source != "literal" and set(plain_words(sense)) - have:
            hits.append(SlangHit(term, sense, source))
    hits = tuple(hits)
    return Expansion(query, expanded_text(query, hits), hits, detect_place_type(query))


def expanded_text(query: str, hits: tuple[SlangHit, ...]) -> str:
    """The query plus the plain words of each hit's sense."""
    return " ".join([query, *(w for h in hits for w in plain_words(h.meaning))])
