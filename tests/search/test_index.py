import numpy as np
import pandas as pd
import pytest

from vibecheck.schema import Result
from vibecheck.search.index import IndexPaths, load_index, place_card
from vibecheck.testing import COMMON_WORDS, LEXICON, VIBE_TAGS, FakeEncoder, fake_index


def test_missing_required_file_names_the_fix(tmp_path):
    with pytest.raises(FileNotFoundError, match="uv run poe index"):
        load_index(IndexPaths.under(tmp_path), encoder=FakeEncoder())


def test_missing_file_is_named(tmp_path, write_fixture_files):
    paths = write_fixture_files(tmp_path, skip=["embeddings"])
    with pytest.raises(FileNotFoundError, match="embeddings.npy") as err:
        load_index(paths, encoder=FakeEncoder())
    assert "sentences.parquet" not in str(err.value)


def test_missing_vibe_tags_means_empty_tags(tmp_path, write_fixture_files):
    paths = write_fixture_files(tmp_path, skip=["vibe_tags"])
    assert load_index(paths, encoder=FakeEncoder()).vibe_tags == {}


def test_loads_every_part_of_the_fixture_world(tmp_path, write_fixture_files):
    encoder = FakeEncoder()
    index, want = load_index(write_fixture_files(tmp_path), encoder=encoder), fake_index()
    pd.testing.assert_frame_equal(index.sentences, want.sentences)
    assert np.array_equal(index.embeddings, want.embeddings) and index.embeddings.dtype == np.float16
    assert index.places.index.name == "gmap_id" and index.places.loc["p_fancy", "name"] == "Gilded Steakhouse"
    assert index.encoder is encoder and index.bm25 is not None
    assert index.lexicon == {term: list(senses) for term, senses in LEXICON.items()}
    assert index.common_words == COMMON_WORDS and index.vibe_tags == VIBE_TAGS


def test_load_index_is_cached(tmp_path, write_fixture_files):
    paths, encoder = write_fixture_files(tmp_path), FakeEncoder()
    assert load_index(paths, encoder=encoder) is load_index(paths, encoder=encoder)


def test_sentiment_must_line_up_with_sentences(tmp_path, write_fixture_files):
    paths = write_fixture_files(tmp_path)
    pd.DataFrame({"sentence_id": [0, 1], "label": ["positive", "negative"]}).to_parquet(paths.sentiment)
    with pytest.raises(ValueError, match="sentence_sentiment.parquet"):
        load_index(paths, encoder=FakeEncoder())


def test_embeddings_must_have_a_row_per_sentence(tmp_path, write_fixture_files):
    paths = write_fixture_files(tmp_path)
    np.save(paths.embeddings, np.zeros((3, 8), dtype=np.float16))
    with pytest.raises(ValueError, match="embeddings.npy"):
        load_index(paths, encoder=FakeEncoder())


def test_place_card_shows_evidence_text(index):
    card = place_card(index, Result("p_fancy", 1.0, (6, 7), ()))
    assert card.name == "Gilded Steakhouse" and card.evidence_texts[0].startswith("Very upscale")


def test_place_card_details_from_saved_files(tmp_path, write_fixture_files):
    index = load_index(write_fixture_files(tmp_path), encoder=FakeEncoder())
    card = place_card(index, Result("p_cozy", 2.0, (2, 0), ()))
    assert (card.category, card.price, card.rating, card.num_reviews) == ("Cafe", "$", 4.6, 120)
    assert card.vibe_tags == ("comfy couches", "warm light")
    assert card.evidence_texts == ("Good coffee and warm light.", "Super cozy spot with comfy couches.")


def test_place_card_without_price_tags_or_evidence(index):
    index.places.loc["p_taco", "price"] = None
    card = place_card(index, Result("p_taco", 0.5, (), ()))
    assert card.price is None and card.vibe_tags == () and card.evidence_texts == ()
