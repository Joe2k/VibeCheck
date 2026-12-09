"""The web app: a small JSON API over search, plus the static site in web/.

uv run poe web          (real index; VIBECHECK_FAKE=1 for the 6-place test world)
"""

import os
import tempfile
import threading
import urllib.parse
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from vibecheck.app import explorer, why
from vibecheck.app.view import NOTE, UNSUPPORTED
from vibecheck.config import (
    GRADES_PATH,
    RUNS_PATH,
    SENTIMENT_LABELS,
    TEST_SET_PATH,
    TOP_K,
    WEB_CACHE_DIR,
    WEB_DIR,
    WEB_MAX_K,
    WEB_SEARCH_SLOTS,
)
from vibecheck.schema import PlaceCard
from vibecheck.search.hybrid import search
from vibecheck.search.index import SearchIndex, load_index, place_card
from vibecheck.search.systems import SYSTEMS
from vibecheck.slang.expand import expanded_text

# Searches where the slang step picks the right meaning and both S4 and S6 return good places (checked by hand):
# vibe, looks, mood and style first, then food. Test searches among them score nDCG@10 0.91 to 1.00.
EXAMPLES = (
    "vibey places to eat",
    "instagrammable cafe",
    "chill cafe",
    "swanky bar",
    "dumplings that go crazy",
    "brunch spots that slap",
    "late night munchies",
    "goated tacos",
)
LIVE_SYSTEMS = tuple(s for s in SYSTEMS if s != "S5")  # S5 calls a paid LLM on every search
SYSTEM_NAMES = {
    "S1": "Keyword (BM25)",
    "S2": "Meaning (embeddings)",
    "S3": "Keyword + meaning",
    "S4": "VibeCheck (+ slang)",
    "S6": "VibeCheck + re-rank",
}
SCORE_NAMES = {**SYSTEM_NAMES, "S5": "LLM rewrite (not live)"}
SEARCH_SLOTS = threading.BoundedSemaphore(WEB_SEARCH_SLOTS)  # extra searches wait their turn


def _index(request: Request) -> SearchIndex:
    return request.app.state.index


router = APIRouter(prefix="/api")
Index = Annotated[SearchIndex, Depends(_index)]


def card_json(index: SearchIndex, card: PlaceCard, rank: int) -> dict:
    """A place card plus where the place is and a Google Maps link."""
    place = index.places.loc[card.gmap_id]
    lat, lon, address = place.get("lat"), place.get("lon"), place.get("address")
    query = f"{card.name} {address}" if isinstance(address, str) else f"{card.name} San Francisco"
    return {
        "rank": rank,
        **asdict(card),
        "group": place.get("group"),
        "address": address if isinstance(address, str) else None,
        "lat": explorer.num(lat),
        "lon": explorer.num(lon),
        "maps_url": "https://www.google.com/maps/search/?api=1&query=" + urllib.parse.quote(query),
    }


@router.get("/healthz")
def healthz(index: Index) -> dict:
    return {"ok": True, "places": len(index.places)}


@router.get("/examples")
def examples() -> list[str]:
    return list(EXAMPLES)


@router.get("/systems")
def systems() -> dict:
    return SYSTEM_NAMES


@router.get("/search")
def search_places(index: Index, request: Request, q: str, system: str = "S4", k: int = TOP_K) -> dict:
    """Ranked place cards, the slang found, what was actually searched for and why each place matched."""
    if system not in LIVE_SYSTEMS:
        raise HTTPException(400, f"system must be one of {', '.join(LIVE_SYSTEMS)}")
    with SEARCH_SLOTS:
        results = search(index, q, system, k=max(1, min(k, WEB_MAX_K)))
    hits = results[0].slang if results else ()
    searched_for = expanded_text(q, hits)
    words = why.keywords(q, searched_for)
    query_vec = np.asarray(index.encoder.encode([searched_for], normalize_embeddings=True)[0], dtype=np.float32)
    reviews, lemmas = request.app.state.reviews, {w["word"] for w in words}
    return {
        "query": q,
        "system": system,
        "slang": [asdict(h) for h in hits],
        "searched_for": searched_for,
        "keywords": words,
        "note": NOTE if UNSUPPORTED.search(q) else None,
        "results": [
            card_json(index, place_card(index, r), i)
            | {"evidence": why.evidence(index, reviews, r.gmap_id, r.evidence, lemmas, query_vec)}
            for i, r in enumerate(results, 1)
        ],
    }


@router.get("/slang")
def slang(index: Index, term: str) -> dict:
    key = term.strip().lower()
    senses = [{"meaning": m, "source": s} for m, s in index.lexicon.get(key, []) if s != "literal"]
    return {"term": key, "senses": senses}


@router.get("/similarity")
def similarity(index: Index, a: str, b: str) -> dict:
    va, vb = index.encoder.encode([a, b]).astype(np.float32)
    cosine = float(va @ vb / max(np.linalg.norm(va) * np.linalg.norm(vb), 1e-9))
    return {"a": a, "b": b, "cosine": round(cosine, 4)}


@router.get("/place/{gmap_id}")
def place(index: Index, gmap_id: str) -> dict:
    """One place: how its review sentences feel, a few of each, and its vibe tags."""
    if gmap_id not in index.places.index:
        raise HTTPException(404, "no such place")
    rows = index.sentences[index.sentences["gmap_id"] == gmap_id]
    counts = rows["label"].value_counts()
    return {
        "id": gmap_id,
        "name": index.places.at[gmap_id, "name"],
        "group": index.places.loc[gmap_id].get("group"),
        "sentiment": {label: int(counts.get(label, 0)) for label in SENTIMENT_LABELS},
        "samples": {label: rows.loc[rows["label"] == label, "text"].head(3).tolist() for label in SENTIMENT_LABELS},
        "tags": list(index.vibe_tags.get(gmap_id, ())),
    }


@router.get("/explore/summary")
def explore_summary(index: Index) -> dict:
    return explorer.summary(index)


@router.get("/explore/places")
def explore_places(index: Index, request: Request) -> list:
    path = request.app.state.cache_dir / f"places_{len(index.places)}.json"
    return explorer.cached(path, lambda: explorer.place_points(index))


@router.get("/explore/scores")
def explore_scores() -> dict:
    if not all(p.exists() for p in (RUNS_PATH, GRADES_PATH, TEST_SET_PATH)):
        return {"rows": [], "caption": ""}
    runs, grades, test_set = (pd.read_parquet(p) for p in (RUNS_PATH, GRADES_PATH, TEST_SET_PATH))
    return explorer.engine_scores(runs, grades, test_set, SCORE_NAMES)


def create_app(
    index: SearchIndex | None = None, cache_dir: Path | None = None, reviews: why.Reviews | None = None
) -> FastAPI:
    """The app. With no `index`, loads the real one and the full reviews (or the fake world if VIBECHECK_FAKE=1)
    at startup. With an `index`, full reviews come from `reviews` only."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.index is None:
            if fake:
                from vibecheck.testing import fake_index

                app.state.index = fake_index()
            else:
                app.state.index = load_index()
                app.state.reviews = why.load_reviews()
                for system in LIVE_SYSTEMS:  # load every model now so the first visitor doesn't wait
                    search(app.state.index, EXAMPLES[0], system)
        yield

    app = FastAPI(title="VibeCheck", lifespan=lifespan)
    fake = os.environ.get("VIBECHECK_FAKE")
    app.state.index = index
    app.state.reviews = reviews or {}
    app.state.cache_dir = cache_dir or (Path(tempfile.gettempdir()) / "vibecheck-fake" if fake else WEB_CACHE_DIR)
    app.add_middleware(GZipMiddleware, minimum_size=1000)

    @app.middleware("http")
    async def revalidate_page_files(request, call_next):  # so a redeploy shows without a hard reload
        response = await call_next(request)
        if not request.url.path.startswith("/api"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    app.include_router(router)
    app.mount("/static", StaticFiles(directory=WEB_DIR, check_dir=False), name="static")
    app.add_api_route("/", lambda: FileResponse(WEB_DIR / "index.html"), include_in_schema=False)
    return app
