"""The Task 1 stubs that are real code: other tasks' tests rely on them before those tasks merge."""

import json

import numpy as np
import pandas as pd
import pytest

from vibecheck import llm
from vibecheck.data.sentences import lemmatize, load_nlp
from vibecheck.schema import Expansion, SlangHit
from vibecheck.search.index import SearchIndex, load_index
from vibecheck.search.keyword import Bm25Index, keyword_search, load_bm25, save_bm25
from vibecheck.slang.dictionaries import load_common_words, load_lexicon
from vibecheck.slang.expand import detect_place_type, expand

TEXTS = ["Perfect quiet place to study for hours.", "Calm and peaceful.", "Quiet corners for a date."]
LEXICON = {"boujee": [("Fancy, upscale and luxurious.", "urban_dictionary")], "quiet": [("Secret.", "wiktionary")]}


def tiny_index(texts: list[str]) -> SearchIndex:
    sentences = pd.DataFrame({"sentence_id": range(len(texts)), "text": texts, "lemmas": lemmatize(texts)})
    return SearchIndex(sentences, pd.DataFrame(), np.zeros((len(texts), 8)), None, None, {}, frozenset(), {})


def test_lemmas_are_lowercase_content_words():
    assert lemmatize(["The flies were everywhere!", "", "!!!"]) == ["fly", "", ""]


def test_nlp_splits_sentences_without_the_parser():
    nlp = load_nlp()
    assert "parser" not in nlp.pipe_names and nlp is load_nlp()
    assert [s.text for s in nlp("Cozy. Warm!").sents] == ["Cozy.", "Warm!"]


def test_bm25_pickle_round_trip(tmp_path):
    bm25 = Bm25Index({"cozy": {0: 2}}, np.array([3, 4]), {"cozy": 0.7}, 3.5)
    save_bm25(bm25, tmp_path / "sub" / "bm25.pkl")
    back = load_bm25(tmp_path / "sub" / "bm25.pkl")
    assert back.postings == bm25.postings and back.idf == bm25.idf and back.avg_len == 3.5
    assert back.lengths.tolist() == [3, 4]


def test_keyword_search_counts_shared_lemmas_and_applies_the_mask():
    index = tiny_index(TEXTS)
    assert keyword_search(index, "quiet study") == [(0, 2.0), (2, 1.0)]
    assert keyword_search(index, "quiet study", mask=np.array([False, True, True])) == [(2, 1.0)]
    assert keyword_search(index, "quiet study", k=1) == [(0, 2.0)]
    assert keyword_search(index, "zzzz") == [] and keyword_search(index, "") == []


def test_place_type_is_a_whole_word():
    assert [detect_place_type(q) for q in ["good coffee", "cocktail bar", "barber", ""]] == ["cafe", "bar", None, None]


def test_expand_appends_the_first_sense_and_skips_common_words():
    e = expand(LEXICON, None, "BOUJEE dinner spot")
    assert e.hits == (SlangHit("boujee", "Fancy, upscale and luxurious.", "urban_dictionary"),)
    assert e.expanded_text == "BOUJEE dinner spot fancy upscale luxurious"
    assert expand(LEXICON, None, "quiet cafe", frozenset({"quiet"})) == Expansion(
        "quiet cafe", "quiet cafe", (), "cafe"
    )
    assert expand(LEXICON, None, "").hits == ()


def test_llm_replies_are_cached_and_errors_are_not(tmp_path):
    calls = []
    assert llm.complete("m", "p", transport=lambda m, p: calls.append(p) or "hi", cache_dir=tmp_path) == "hi"
    assert llm.complete("m", "p", transport=lambda m, p: "other", cache_dir=tmp_path) == "hi" and len(calls) == 1

    def boom(model: str, prompt: str) -> str:
        raise ConnectionError("down")

    with pytest.raises(llm.LLMError):
        llm.complete("m", "new prompt", transport=boom, cache_dir=tmp_path / "fresh")
    assert not (tmp_path / "fresh").exists()


@pytest.mark.parametrize("empty", [None, "", "  \n"])
def test_llm_empty_replies_raise_and_are_not_cached(tmp_path, empty):
    with pytest.raises(llm.LLMError):
        llm.complete("m", "p", transport=lambda m, p: empty, cache_dir=tmp_path)
    assert not list(tmp_path.iterdir())
    assert llm.complete("m", "p", transport=lambda m, p: "hi", cache_dir=tmp_path) == "hi"


def test_llm_ignores_an_empty_reply_already_in_the_cache(tmp_path):
    llm.complete("m", "p", transport=lambda m, p: "hi", cache_dir=tmp_path)
    (cached,) = tmp_path.iterdir()
    cached.write_text(json.dumps({"model": "m", "prompt": "p", "reply": None}), encoding="utf-8")
    assert llm.complete("m", "p", transport=lambda m, p: "fresh", cache_dir=tmp_path) == "fresh"


def test_lexicon_and_common_words_readers(tmp_path):
    senses = pd.DataFrame(
        {"term": ["slaps", "slaps"], "sense": ["Makeup.", "Excellent."], "source": ["wiktionary"] * 2}
    )
    senses.to_parquet(tmp_path / "s.parquet")
    assert load_lexicon(tmp_path / "s.parquet") == {"slaps": [("Makeup.", "wiktionary"), ("Excellent.", "wiktionary")]}
    (tmp_path / "c.txt").write_text("good\nquiet\n\n", encoding="utf-8")
    assert load_common_words(tmp_path / "c.txt") == frozenset({"good", "quiet"})


def test_load_index_stub_is_empty_and_cached():
    index = load_index()
    assert index is load_index() and len(index.sentences) == 0 and index.vibe_tags == {}
