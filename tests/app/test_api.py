import dataclasses

import pytest
from fastapi.testclient import TestClient

from vibecheck.app.api import EXAMPLES, create_app
from vibecheck.testing import fake_index


@pytest.fixture
def client(index, tmp_path):
    return TestClient(create_app(index, cache_dir=tmp_path))


def test_search_returns_ranked_cards_with_slang(client):
    body = client.get("/api/search", params={"q": "boujee dinner spot", "system": "S4"}).json()
    top = body["results"][0]
    assert top["rank"] == 1 and top["name"] == "Gilded Steakhouse" and top["evidence_texts"]
    assert body["slang"][0]["term"] == "boujee" and "fancy" in body["searched_for"].lower()
    assert {"group", "vibe_tags", "maps_url", "lat", "lon", "num_reviews"} <= top.keys()  # fields app.js reads
    assert body["note"] is None


def test_keyword_search_searches_the_words_as_typed(client):
    body = client.get("/api/search", params={"q": "boujee dinner spot", "system": "S1"}).json()
    assert body["slang"] == [] and body["searched_for"] == "boujee dinner spot"


@pytest.mark.parametrize("system", ["S5", "S9"])
def test_search_refuses_paid_or_unknown_systems(client, system):
    assert client.get("/api/search", params={"q": "cozy cafe", "system": system}).status_code == 400


def test_blank_search_is_empty_not_an_error(client):
    assert client.get("/api/search", params={"q": " ?! "}).json()["results"] == []


def test_search_notes_what_it_cannot_do(client):
    assert "neighbourhood" in client.get("/api/search", params={"q": "cheap bar in the Mission"}).json()["note"]


@pytest.mark.parametrize(("k", "most"), [(0, 1), (500, 20)])
def test_k_is_clamped(client, k, most):
    assert 1 <= len(client.get("/api/search", params={"q": "cozy", "system": "S1", "k": k}).json()["results"]) <= most


def test_examples_are_test_searches(client):
    assert client.get("/api/examples").json() == list(EXAMPLES)


def test_slang_lookup(client):
    assert client.get("/api/slang", params={"term": "Boujee"}).json()["senses"][0]["meaning"].startswith("Fancy")
    assert client.get("/api/slang", params={"term": "zzzz"}).json()["senses"] == []


def test_similarity_of_a_phrase_with_itself_is_one(client):
    body = client.get("/api/similarity", params={"a": "cozy cafe", "b": "cozy cafe"}).json()
    assert body["cosine"] == pytest.approx(1.0, abs=1e-3)


def test_place_shows_its_sentiment(client):
    body = client.get("/api/place/p_cozy").json()
    assert body["name"] == "Cozy Corner Cafe" and body["sentiment"] == {"positive": 2, "neutral": 0, "negative": 1}
    assert client.get("/api/place/nope").status_code == 404


def test_explore_places_has_a_point_per_place(client):
    points = client.get("/api/explore/places").json()
    assert len(points) == 6 and {"x", "y", "group", "name"} <= points[0].keys()


def test_home_page_is_served(client):
    assert "VibeCheck" in client.get("/").text


def test_plain_senses_are_not_shown_as_slang(tmp_path):
    # The lexicon keeps plain senses of everyday words ("lit" = "Illuminated.") for search to weigh, never to show.
    world = dataclasses.replace(fake_index(), lexicon={"lit": [("Fun.", "wiktionary"), ("Illuminated.", "literal")]})
    client = TestClient(create_app(world, cache_dir=tmp_path))
    assert client.get("/api/slang", params={"term": "lit"}).json()["senses"] == [
        {"meaning": "Fun.", "source": "wiktionary"}
    ]
    summary = client.get("/api/explore/summary").json()
    assert summary["slang_senses"] == 1 and summary["slang_sources"] == {"wiktionary": 1}


@pytest.mark.parametrize("path", ["/", "/static/app.js"])
def test_page_files_are_rechecked_on_every_load(client, path):
    response = client.get(path)
    assert response.status_code == 200 and response.headers["cache-control"] == "no-cache"


def test_search_lists_the_words_it_looks_for_marking_the_ones_slang_added(client):
    body = client.get("/api/search", params={"q": "boujee dinner spot", "system": "S4"}).json()
    words = {k["word"]: k["from_slang"] for k in body["keywords"]}
    assert words["dinner"] is False and words["fancy"] is True


def test_each_evidence_line_says_what_matched_and_carries_its_whole_review(index, tmp_path):
    sid = 0
    gmap_id, line = index.sentences.loc[sid, ["gmap_id", "text"]]
    review = f"First visit. {line} Would come back."
    client = TestClient(create_app(index, cache_dir=tmp_path, reviews={gmap_id: [(review, 5.0)]}))
    body = client.get("/api/search", params={"q": line, "system": "S3"}).json()
    card = next(c for c in body["results"] if c["gmap_id"] == gmap_id)
    ev = next(e for e in card["evidence"] if e["text"] == line)
    assert ev["review"] == {"text": review, "rating": 5.0}
    assert ev["matched"] and all(w.lower() in line.lower() for w in ev["matched"])
    assert -1 <= ev["meaning"] <= 1
    others = [e for c in body["results"] for e in c["evidence"] if c["gmap_id"] != gmap_id]
    assert all(e["review"] is None for e in others)  # no review text for them: shown as the line only


def test_evidence_marks_words_close_in_meaning_to_a_search_word(client):
    body = client.get("/api/search", params={"q": "quiet study spot", "system": "S3"}).json()
    lines = {e["text"]: e for c in body["results"] for e in c["evidence"]}
    calm = lines["Calm and peaceful in the morning."]
    close = {c["word"]: c["like"] for c in calm["close"]}
    assert close["Calm"] == "quiet" and close["peaceful"] == "quiet"
    study = lines["Perfect quiet place to study for hours."]
    assert "quiet" in study["matched"] and "quiet" not in {c["word"] for c in study["close"]}  # same word: yellow
