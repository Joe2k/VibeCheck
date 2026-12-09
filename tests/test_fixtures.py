import numpy as np
import pytest

from vibecheck import llm
from vibecheck.testing import FakeEncoder


def test_fake_encoder_knows_words_but_not_slang(encoder):
    fancy, boujee, upscale = encoder.encode(["fancy place", "boujee place", "upscale spot"])
    assert fancy @ upscale > 0.7
    assert fancy @ boujee < 0.3


def test_fake_encoder_shape_and_empty_text(encoder):
    vecs = encoder.encode(["cozy couches", ""])
    assert vecs.shape == (2, 8) and vecs.dtype == np.float32
    assert np.linalg.norm(vecs[0]) == pytest.approx(1) and not vecs[1].any()
    assert encoder.encode(["cozy cozy"], normalize_embeddings=False)[0, 2] == 2


def test_fake_encoder_is_hashable():
    assert hash(FakeEncoder()) is not None


def test_fake_index_is_aligned(index):
    assert len(index.sentences) == 16 == index.embeddings.shape[0]
    assert index.embeddings.dtype == np.float16
    assert index.sentences.loc[1, "label"] == "negative"
    assert set(index.places.index) == {"p_cozy", "p_study", "p_fancy", "p_taco", "p_dive", "p_lounge"}


def test_fake_index_lemmas_and_ids(index):
    assert index.sentences["sentence_id"].tolist() == list(range(16))
    assert index.sentences.loc[9, "lemmas"] == "taco delicious"
    assert len(index.bm25.lengths) == 16 and index.vibe_tags == {}


def test_test_set_and_grades(test_set, grades):
    assert test_set["query_id"].tolist() == ["q001", "q002", "q003", "q004", "q005"]
    assert test_set["split"].value_counts().to_dict() == {"test": 3, "practice": 2}
    assert len(grades) == 11 and set(grades["query_id"]) == set(test_set["query_id"])


def test_tests_cannot_reach_the_network():
    with pytest.raises(llm.LLMError, match="tests don't call the network"):
        llm.complete("any/model", "hello")
