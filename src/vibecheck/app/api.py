"""The web app: a small JSON API over search, plus the static site in web/.

uv run poe web          (real index; VIBECHECK_FAKE=1 for the 6-place test world)
"""

import os
import urllib.parse
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from vibecheck.app import explorer
from vibecheck.app.view import demo_view
from vibecheck.config import GRADES_PATH, PROCESSED_DIR, ROOT, RUNS_PATH, TEST_SET_PATH, TOP_K
from vibecheck.schema import PlaceCard
from vibecheck.search.hybrid import HAS_WORD, search
from vibecheck.search.index import SearchIndex, load_index, place_card
from vibecheck.search.systems import SYSTEMS
from vibecheck.slang.expand import expand

WEB_DIR = ROOT / "web"
# Hand-written test searches (frozen test set), one per kind: clicking one runs it.
EXAMPLES = (
    "bougie cocktail lounge",
    "dumplings that go crazy",
    "spot where the staff is mad friendly",
    "quiet bar where we can actually talk",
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
        "lat": explorer._num(lat),
        "lon": explorer._num(lon),
        "maps_url": "https://www.google.com/maps/search/?api=1&query=" + urllib.parse.quote(query),
    }


def create_app(index: SearchIndex | None = None, cache_dir: Path = PROCESSED_DIR / "web_cache") -> FastAPI:
    """The app. With no `index`, loads the real one (or the fake world if VIBECHECK_FAKE=1) at startup."""
    state: dict = {"index": index}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if state["index"] is None:
            if os.environ.get("VIBECHECK_FAKE"):
                from vibecheck.testing import fake_index

                state["index"] = fake_index()
            else:
                state["index"] = load_index()
        yield

    app = FastAPI(title="VibeCheck", lifespan=lifespan)
    app.add_middleware(GZipMiddleware, minimum_size=1000)

    def idx() -> SearchIndex:
        return state["index"]

    @app.get("/api/healthz")
    def healthz() -> dict:
        return {"ok": True, "places": len(idx().places)}

    @app.get("/api/examples")
    def examples() -> list[str]:
        return list(EXAMPLES)

    @app.get("/api/systems")
    def systems() -> dict:
        return SYSTEM_NAMES

    @app.get("/api/search")
    def search_places(q: str, system: str = "S4", k: int = TOP_K) -> dict:
        if system not in LIVE_SYSTEMS:
            raise HTTPException(400, f"system must be one of {', '.join(LIVE_SYSTEMS)}")
        index, k = idx(), max(1, min(k, 20))
        slang, searched_for = [], q
        if SYSTEMS[system].query == "expanded" and HAS_WORD.search(q):
            expansion = expand(index.lexicon, index.encoder, q, index.common_words)
            slang, searched_for = [asdict(h) for h in expansion.hits], expansion.expanded_text
        results = search(index, q, system, k=k)
        cards = [card_json(index, place_card(index, r), i) for i, r in enumerate(results, 1)]
        return {"query": q, "system": system, "slang": slang, "searched_for": searched_for, "results": cards}

    @app.get("/api/compare")
    def compare(q: str) -> dict:
        index, view = idx(), demo_view(idx(), q)
        return {
            "slang": [asdict(h) for h in view.slang],
            "vibecheck": [card_json(index, c, i) for i, c in enumerate(view.vibecheck, 1)],
            "keyword": [card_json(index, c, i) for i, c in enumerate(view.keyword, 1)],
            "note": view.note,
        }

    @app.get("/api/slang")
    def slang(term: str) -> dict:
        key = term.strip().lower()
        senses = idx().lexicon.get(key, [])
        return {"term": key, "senses": [{"meaning": m, "source": s} for m, s in senses]}

    @app.get("/api/similarity")
    def similarity(a: str, b: str) -> dict:
        va, vb = idx().encoder.encode([a, b]).astype(np.float32)
        cosine = float(va @ vb / max(np.linalg.norm(va) * np.linalg.norm(vb), 1e-9))
        return {"a": a, "b": b, "cosine": round(cosine, 4)}

    @app.get("/api/place/{gmap_id}")
    def place(gmap_id: str) -> dict:
        index = idx()
        if gmap_id not in index.places.index:
            raise HTTPException(404, "no such place")
        rows = index.sentences[index.sentences["gmap_id"] == gmap_id]
        counts = rows["label"].value_counts()
        samples = {label: rows.loc[rows["label"] == label, "text"].head(3).tolist() for label in explorer.LABELS}
        p = index.places.loc[gmap_id]
        return {
            "id": gmap_id,
            "name": p["name"],
            "group": p.get("group"),
            "sentiment": {label: int(counts.get(label, 0)) for label in explorer.LABELS},
            "samples": samples,
            "tags": list(index.vibe_tags.get(gmap_id, ())),
        }

    @app.get("/api/explore/summary")
    def explore_summary() -> dict:
        return explorer.summary(idx())

    @app.get("/api/explore/places")
    def explore_places() -> list:
        return explorer.cached(cache_dir / f"places_{len(idx().places)}.json", lambda: explorer.place_points(idx()))

    @app.get("/api/explore/scores")
    def explore_scores() -> dict:
        if not all(p.exists() for p in (RUNS_PATH, GRADES_PATH, TEST_SET_PATH)):
            return {"rows": [], "caption": ""}
        return explorer.engine_scores(
            pd.read_parquet(RUNS_PATH), pd.read_parquet(GRADES_PATH), pd.read_parquet(TEST_SET_PATH), SCORE_NAMES
        )

    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    @app.get("/")
    def home() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    return app
