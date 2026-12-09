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
    ud = pd.DataFrame({"word": ["rizz"] * 4, "up_votes": [5, 50, 20, 10], "definition": ["a", "b", "c", "d"]})
    out = build_slang_senses(wiki, ud, common=set())
    assert out[out.source == "wiktionary"].shape[0] == 2
    assert out[out.source == "urban_dictionary"]["sense"].tolist() == ["b", "c", "d"]


def test_urban_dictionary_only_fills_terms_wiktionary_lacks():
    # UD's top "bae" is "Bacon And Eggs": with a Wiktionary sense ("Darling.") around, UD's jokes stay out.
    wiki = pd.DataFrame({"term": ["bae"], "gloss": ["Darling."]})
    ud = pd.DataFrame({"word": ["bae", "rizz"], "up_votes": [900, 300], "definition": ["Bacon And Eggs.", "Charm."]})
    out = build_slang_senses(wiki, ud, common=set())
    assert out.values.tolist() == [["bae", "Darling.", "wiktionary"], ["rizz", "Charm.", "urban_dictionary"]]


def test_drug_and_weapon_senses_are_dropped():
    wiki = pd.DataFrame({"term": ["dope", "dope"], "gloss": ["Marijuana.", "Amazing; cool."]})
    assert build_slang_senses(wiki, EMPTY_UD, common=set())["sense"].tolist() == ["Amazing; cool."]


def test_everyday_words_and_phrases_come_with_their_plain_senses():
    everyday = pd.DataFrame(
        [
            ("lit", "adj", "Exciting; fun.", True),
            ("lit", "adj", "Illuminated.", False),
            ("lit", "intj", "Cool!", True),  # interjections never describe a place
            ("hit different", "verb", "To affect someone deeply.", True),
            ("go big home", "verb", "To win.", True),  # only one- and two-word terms
            ("lamp", "noun", "A light.", False),  # no slang sense left
            ("boujee", "adj", "Fancy and posh.", True),  # not common: only `wiki` speaks for it
        ],
        columns=["term", "pos", "gloss", "slang"],
    )
    wiki = pd.DataFrame({"term": ["boujee"], "gloss": ["Fancy."]})
    out = build_slang_senses(wiki, EMPTY_UD, common={"lit", "lamp"}, everyday=everyday)
    assert out.values.tolist() == [
        ["boujee", "Fancy.", "wiktionary"],
        ["hit different", "To affect someone deeply.", "wiktionary"],
        ["lit", "Exciting; fun.", "wiktionary"],
        ["lit", "Illuminated.", "literal"],
    ]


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
