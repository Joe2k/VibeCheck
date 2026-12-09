"""Why a place matched: the words the search looks for, and for each evidence line the words it shares with
them, how close it is in meaning, and the whole review it came from."""

from pathlib import Path

import numpy as np
import pandas as pd

from vibecheck.config import REVIEWS_PATH
from vibecheck.data.sentences import lemmatize, load_nlp
from vibecheck.search.index import SearchIndex

Reviews = dict[str, list[tuple[str, float]]]  # gmap_id -> (review text, stars)
# Word pairs at least this close (cosine of their embeddings) count as "close in meaning": great, fantastic,
# amazing ~ excellent (0.6-0.8), relaxed ~ chill (0.5); unrelated pairs like great ~ dumpling stay near 0.1-0.3.
CLOSE_COSINE = 0.5
_word_vecs: dict[tuple[int, str], np.ndarray] = {}  # ponytail: grows with the words seen; fine for reviews


def _vectors(index: SearchIndex, words: list[str]) -> np.ndarray:
    """Unit embeddings of `words`, cached per word."""
    enc = id(index.encoder)
    new = [w for w in dict.fromkeys(words) if (enc, w) not in _word_vecs]
    if new:
        for w, v in zip(new, index.encoder.encode(new, normalize_embeddings=True), strict=True):
            _word_vecs[enc, w] = np.asarray(v, dtype=np.float32)
    return np.stack([_word_vecs[enc, w] for w in words])


def load_reviews(path: Path = REVIEWS_PATH) -> Reviews:
    """Every kept review by place, or {} if the file is missing."""
    if not path.exists():
        return {}
    df = pd.read_parquet(path, columns=["gmap_id", "rating", "text"]).dropna(subset=["text"])
    out: Reviews = {}
    for gmap_id, rating, text in zip(df["gmap_id"], df["rating"], df["text"], strict=True):
        out.setdefault(gmap_id, []).append((text, float(rating)))
    return out


def keywords(query: str, searched_for: str) -> list[dict]:
    """The base forms keyword search looks for (BM25 reads `searched_for`), each marked if slang added it."""
    typed = set(lemmatize([query])[0].split())
    found = dict.fromkeys(lemmatize([searched_for])[0].split())
    return [{"word": w, "from_slang": w not in typed} for w in found]


def evidence(
    index: SearchIndex, reviews: Reviews, gmap_id: str, sentence_ids: tuple[int, ...], words: set[str], query_vec
) -> list[dict]:
    """Per evidence line: its text, its words whose base form is in `words` ("matched"), its other words close in
    meaning to one of `words` ("close": word, like), its cosine to the search, and the review it came from (None
    if not found)."""
    texts = index.sentences["text"].iloc[list(sentence_ids)].tolist()
    nlp = load_nlp()
    out = []
    with nlp.select_pipes(disable=["senter"]):
        for sid, text, doc in zip(sentence_ids, texts, nlp.pipe(texts), strict=True):
            matched = dict.fromkeys(t.text for t in doc if t.is_alpha and t.lemma_.lower() in words)
            close = _close(index, [t for t in doc if t.is_alpha and not t.is_stop and t.text not in matched], words)
            review = next(((r, stars) for r, stars in reviews.get(gmap_id, ()) if text in r), None)
            out.append(
                {
                    "text": text,
                    "matched": list(matched),
                    "close": close,
                    "meaning": round(float(np.asarray(index.embeddings[sid], dtype=np.float32) @ query_vec), 2),
                    "review": {"text": review[0], "rating": review[1]} if review else None,
                }
            )
    return out


def _close(index: SearchIndex, tokens, words: set[str]) -> list[dict]:
    """Tokens whose embedding is within CLOSE_COSINE of a search word, each with the word it's closest to."""
    targets = sorted(words)
    if not tokens or not targets:
        return []
    sims = _vectors(index, [t.lemma_.lower() for t in tokens]) @ _vectors(index, targets).T
    out = {}
    for token, row in zip(tokens, sims, strict=True):
        best = int(np.argmax(row))
        if row[best] >= CLOSE_COSINE and token.text not in out:
            out[token.text] = {"word": token.text, "like": targets[best], "cosine": round(float(row[best]), 2)}
    return list(out.values())
