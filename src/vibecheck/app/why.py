"""Why a place matched: the words the search looks for, and for each evidence line the words it shares with
them, how close it is in meaning, and the whole review it came from."""

from pathlib import Path

import numpy as np
import pandas as pd

from vibecheck.config import REVIEWS_PATH
from vibecheck.data.sentences import lemmatize, load_nlp
from vibecheck.search.index import SearchIndex

Reviews = dict[str, list[tuple[str, float]]]  # gmap_id -> (review text, stars)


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
    """Per evidence line: its text, its words whose base form is in `words`, its cosine to the search, and the
    review it came from (None if not found)."""
    texts = index.sentences["text"].iloc[list(sentence_ids)].tolist()
    nlp = load_nlp()
    out = []
    with nlp.select_pipes(disable=["senter"]):
        for sid, text, doc in zip(sentence_ids, texts, nlp.pipe(texts), strict=True):
            matched = dict.fromkeys(t.text for t in doc if t.is_alpha and t.lemma_.lower() in words)
            review = next(((r, stars) for r, stars in reviews.get(gmap_id, ()) if text in r), None)
            out.append(
                {
                    "text": text,
                    "matched": list(matched),
                    "meaning": round(float(np.asarray(index.embeddings[sid], dtype=np.float32) @ query_vec), 2),
                    "review": {"text": review[0], "rating": review[1]} if review else None,
                }
            )
    return out
