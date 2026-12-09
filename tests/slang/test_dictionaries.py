import pandas as pd

from vibecheck.slang.dictionaries import (
    best_definitions,
    build_slang_senses,
    common_words,
    everyday_words,
    load_lexicon,
    words,
)


def test_best_definitions_picks_top_voted_and_marks_missing():
    defs = pd.DataFrame(
        {
            "word": ["Lowkey", "lowkey"],
            "up_votes": [300, 900],
            "definition": ["quietly", "to keep;;things secret"],
        }
    )
    best = best_definitions(defs, ["lowkey", "boujee"])
    assert best["lowkey"] == "to keep things secret"
    assert pd.isna(best["boujee"])


EMPTY_UD = pd.DataFrame(columns=["word", "up_votes", "definition"])


def test_keeps_all_wiktionary_and_top_ud_senses():
    wiki = pd.DataFrame({"term": ["slaps", "slaps"], "gloss": ["Makeup.", "To be excellent."]})
    ud = pd.DataFrame({"word": ["slaps"] * 4, "up_votes": [5, 50, 20, 10], "definition": ["a", "b", "c", "d"]})
    out = build_slang_senses(wiki, ud, common=set())
    assert out[out.source == "wiktionary"].shape[0] == 2
    assert out[out.source == "urban_dictionary"]["sense"].tolist() == ["b", "c", "d"]
    assert out["source"].tolist()[:2] == ["wiktionary", "wiktionary"]


def test_common_words_are_not_slang():
    wiki = pd.DataFrame({"term": ["good", "boujee"], "gloss": ["Cool.", "Fancy."]})
    out = build_slang_senses(wiki, EMPTY_UD, common={"good"})
    assert out["term"].tolist() == ["boujee"]


def test_terms_are_normalized_and_ud_fills_wiktionary_gaps():
    wiki = pd.DataFrame({"term": [" Bussin' ", "low-key", "goated"], "gloss": ["Very good.", "Quiet.", None]})
    ud = pd.DataFrame(
        {"word": ["Aesthetic", "slay"], "up_votes": [300, 200], "definition": ["Pretty;;and curated", "  "]}
    )
    out = build_slang_senses(wiki, ud, common=set())
    assert out.values.tolist() == [
        ["aesthetic", "Pretty and curated", "urban_dictionary"],
        ["bussin", "Very good.", "wiktionary"],
    ]


def test_lexicon_shape(tmp_path):
    pd.DataFrame({"term": ["x"], "sense": ["y"], "source": ["wiktionary"]}).to_parquet(tmp_path / "s.parquet")
    assert load_lexicon(tmp_path / "s.parquet") == {"x": [("y", "wiktionary")]}


def test_common_words_counts_sentences_not_occurrences():
    sentences = pd.DataFrame({"text": ["Good good GOOD coffee", "good vibes", "It's lowkey good", "quiet"]})
    assert common_words(sentences, share=0.5) == {"good"}
    assert "its" in common_words(sentences, share=0.0)
    assert words("BUSSIN’ tacos, y'all!") == ["bussin", "tacos", "yall"]


def test_everyday_english_words_are_not_slang():
    assert everyday_words(["homework", "gym", "goated", "boujee", "slaps"]) == {"homework", "gym"}


def test_sexual_and_profane_senses_are_dropped():
    wiki = pd.DataFrame({"term": ["homework", "slaps"], "gloss": ["Sexual intercourse.", "Very good, excellent."]})
    ud = pd.DataFrame({"word": ["slaps"], "up_votes": [500], "definition": ["Fuck yeah it's good"]})
    out = build_slang_senses(wiki, ud, common=set())
    assert out.values.tolist() == [["slaps", "Very good, excellent.", "wiktionary"]]
