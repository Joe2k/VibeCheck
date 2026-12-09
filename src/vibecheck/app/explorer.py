"""Data for the web app's Explore page, computed once from the index and cached as JSON."""

import json
import os
import threading
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from vibecheck.config import SENTIMENT_LABELS, SPLIT_SEED, TSNE_MIN_PLACES, TSNE_PERPLEXITY
from vibecheck.evaluation.metrics import mean_scores, score
from vibecheck.search.index import SearchIndex


def cached(path: Path, build: Callable[[], object]) -> object:
    """JSON at `path`, or build it, write it and return it.

    ponytail: keyed by the caller (place count), not by the embeddings; delete web_cache/ after rebuilding the index.
    """
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    value = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(value), encoding="utf-8")
    os.replace(tmp, path)  # readers never see a half-written file
    return value


def sentiment_counts(index: SearchIndex) -> pd.DataFrame:
    """Rows gmap_id, columns positive / neutral / negative: how many of its review sentences have each label."""
    counts = index.sentences.groupby(["gmap_id", "label"]).size().unstack(fill_value=0)
    return counts.reindex(columns=list(SENTIMENT_LABELS), fill_value=0)


def place_vectors(index: SearchIndex) -> tuple[np.ndarray, pd.Index]:
    """Each place's mean sentence embedding (unit length), and the gmap_ids in row order."""
    codes, gmap_ids = pd.factorize(index.sentences["gmap_id"])
    onehot = csr_matrix((np.ones(len(codes), dtype=np.float32), (codes, np.arange(len(codes)))))
    sums = onehot @ index.embeddings.astype(np.float32)
    return sums / np.linalg.norm(sums, axis=1, keepdims=True).clip(1e-9), gmap_ids


def layout_2d(vectors: np.ndarray) -> np.ndarray:
    """2-D positions where places with similar reviews sit close: PCA to 50 dims, then t-SNE (PCA alone if tiny)."""
    reduced = PCA(n_components=min(50, *vectors.shape), random_state=SPLIT_SEED).fit_transform(vectors)
    if len(vectors) < TSNE_MIN_PLACES:
        xy = reduced[:, :2] if reduced.shape[1] >= 2 else np.column_stack([reduced[:, 0], np.zeros(len(reduced))])
    else:
        tsne = TSNE(n_components=2, perplexity=TSNE_PERPLEXITY, init="pca", random_state=SPLIT_SEED)
        xy = tsne.fit_transform(reduced)
    span = np.ptp(xy, axis=0).clip(1e-9)
    return (xy - xy.min(axis=0)) / span  # 0..1 on both axes


def num(value: object) -> float | None:
    """A float, or None for missing values (JSON has no NaN)."""
    return None if value is None or pd.isna(value) else float(value)


def place_points(index: SearchIndex) -> list[dict]:
    """One point per place with reviews: where it sits on the map and in embedding space, plus what it's like."""
    vectors, gmap_ids = place_vectors(index)
    xy = layout_2d(vectors)
    counts = sentiment_counts(index).reindex(gmap_ids, fill_value=0)
    places = index.places.reindex(gmap_ids)
    points = []
    for i, gmap_id in enumerate(gmap_ids):
        place, n = places.iloc[i], int(counts.iloc[i].sum())
        category = place.get("category")
        points.append(
            {
                "id": gmap_id,
                "name": place["name"],
                "group": place["group"],
                "category": category[0] if category is not None and len(category) else "",
                "rating": num(place.get("avg_rating")),
                "reviews": int(place.get("num_of_reviews", 0) or 0),
                "price": place.get("price") if isinstance(place.get("price"), str) else None,
                "lat": num(place.get("lat")),
                "lon": num(place.get("lon")),
                "x": round(float(xy[i, 0]), 4),
                "y": round(float(xy[i, 1]), 4),
                "n": n,
                "pos": round(counts.iloc[i]["positive"] / max(n, 1), 3),
                "neg": round(counts.iloc[i]["negative"] / max(n, 1), 3),
                "tags": list(index.vibe_tags.get(gmap_id, ()))[:3],
            }
        )
    return points


def summary(index: SearchIndex) -> dict:
    """Headline counts for the Explore page."""
    labels = index.sentences["label"].value_counts()
    groups = index.places["group"].value_counts()
    senses = [source for senses in index.lexicon.values() for _, source in senses if source != "literal"]
    return {
        "places": len(index.places),
        "sentences": len(index.sentences),
        "groups": {g: int(n) for g, n in groups.items()},
        "sentiment": {label: int(labels.get(label, 0)) for label in SENTIMENT_LABELS},
        "slang_terms": len(index.lexicon),
        "slang_senses": len(senses),
        "slang_sources": {s: int(n) for s, n in pd.Series(senses).value_counts().items()} if senses else {},
        "dims": int(index.embeddings.shape[1]),
    }


def engine_scores(runs: pd.DataFrame, grades: pd.DataFrame, test_set: pd.DataFrame, names: dict[str, str]) -> dict:
    """Mean P@5 / MRR / nDCG@10 per system on the test split (all searches, then each kind), graded by the LLM judge."""
    test = test_set[test_set["split"] == "test"]
    systems = sorted(runs["system"].unique())
    scores = score(runs, grades, query_ids=test["query_id"], systems=systems)

    def rows(queries: pd.DataFrame) -> list[dict]:
        means = mean_scores(scores, queries, systems=systems)
        return [
            {"system": s, "name": names.get(s, s), **{c: round(float(v), 4) for c, v in row.items()}}
            for s, row in means.iterrows()
        ]

    views = [{"label": "All", "n": len(test), "rows": rows(test)}]
    for kind in sorted(test["kind"].unique(), key=["slang", "mixed", "plain"].index):
        queries = test[test["kind"] == kind]
        views.append({"label": kind.capitalize(), "n": len(queries), "rows": rows(queries)})
    caption = f"{len(test)} test searches, graded 0-3 by an LLM judge. Hand labels to check the judge are coming."
    return {"rows": views[0]["rows"], "views": views, "caption": caption}
