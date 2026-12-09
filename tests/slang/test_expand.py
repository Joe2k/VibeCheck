from pathlib import Path

import numpy as np
import pytest

from vibecheck.config import MIN_CONTEXTS
from vibecheck.schema import Expansion, SlangHit
from vibecheck.slang import expand as expand_module
from vibecheck.slang.expand import _fits, choose_sense, expand, plain_words, spot_slang


def test_slang_is_expanded_with_plain_words(lexicon, encoder):
    e = expand(lexicon, encoder, "BOUJEE dinner spot")
    assert [h.term for h in e.hits] == ["boujee"]
    assert e.expanded_text == "BOUJEE dinner spot fancy upscale luxurious" and e.place_type is None


def test_sense_is_chosen_by_the_whole_query(lexicon, encoder):
    hit = expand(lexicon, encoder, "burger that slaps").hits[0]
    assert hit.meaning == "To be excellent." and hit.source == "wiktionary"


def test_spelling_variants_match_within_edit_distance_1(lexicon, encoder):
    bussin = expand(lexicon, encoder, "this place is bussin'")
    assert [h.term for h in bussin.hits] == ["bussin"] and bussin.expanded_text.endswith("delicious tasty")
    assert [h.term for h in expand(lexicon, encoder, "boujie dinner").hits] == ["boujee"]
    assert expand(lexicon, encoder, "slap").hits == ()


def test_common_words_are_never_slang(lexicon, encoder, index):
    assert expand(lexicon, encoder, "quiet coffee", index.common_words).hits == ()


def test_no_slang_or_empty_query_is_unchanged(lexicon, encoder):
    assert expand(lexicon, encoder, "good tacos") == Expansion("good tacos", "good tacos", (), None)
    assert expand(lexicon, encoder, "").hits == ()


@pytest.mark.parametrize("query", ["", "!!!", "   ", "'"])
def test_punctuation_only_queries_do_not_crash(lexicon, encoder, query):
    assert expand(lexicon, encoder, query) == Expansion(query, query, (), None)


def test_place_type_and_slang_together(lexicon, encoder):
    e = expand(lexicon, encoder, "Lowkey cafes to grind")
    assert [h.term for h in e.hits] == ["lowkey", "grind"] and e.place_type == "cafe"


def test_two_word_phrases_match_before_their_words(encoder):
    lexicon = {"low key": [("Understated.", "wiktionary")], "key": [("Important.", "wiktionary")]}
    assert spot_slang(lexicon, "a low key bar", frozenset()) == ["low key"]
    assert spot_slang({"coffee and": [("Cheap.", "wiktionary")]}, "coffee and cake", frozenset()) == []


def test_each_term_is_reported_once(lexicon):
    assert spot_slang(lexicon, "boujee boujee BOUJEE", frozenset()) == ["boujee"]


def test_choose_sense_without_an_encoder_takes_the_first(lexicon):
    assert choose_sense(None, "burger that slaps", lexicon["slaps"]) == lexicon["slaps"][0]


def test_plain_words_drop_filler_and_cap_at_five():
    assert plain_words("A person who is fancy, fancy, upscale, classy, elegant and luxurious and posh.") == [
        "fancy",
        "upscale",
        "classy",
        "elegant",
        "luxurious",
    ]


def test_no_hand_written_mapping():
    source = (Path(__file__).parents[2] / "src/vibecheck/slang/expand.py").read_text()
    assert "GAP_QUERIES" not in source


class SpellingEncoder:
    """Like the real model's failure: scores a sense by shared letters with the text it's compared to."""

    def encode(self, texts, normalize_embeddings=True):
        vecs = np.array([[t.lower().count(c) for c in "abcdefghijklmnopqrstuvwxyz"] for t in texts], dtype=float)
        return vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9)


def test_sense_is_scored_against_the_review_anchor_not_the_query(monkeypatch):
    senses = [("Slap bass on a guitar.", "wiktionary"), ("Food, drinks and service.", "wiktionary")]
    monkeypatch.setattr(expand_module, "SENSE_ANCHOR", "food drinks service")
    assert choose_sense(SpellingEncoder(), "burger that slaps", senses) == senses[1]


EVERYDAY = {"lit": [("Exciting and lively.", "wiktionary"), ("Illuminated.", "literal")]}


def test_everyday_word_gets_its_slang_sense_only_when_review_context_fits(encoder):
    lively = encoder.encode(["Lively crowd on Fridays."] * MIN_CONTEXTS)
    assert expand(EVERYDAY, encoder, "lit bars", frozenset({"lit"}), lambda term, rest: lively).hits == (
        SlangHit("lit", "Exciting and lively.", "wiktionary"),
    )
    plain = encoder.encode(["Illuminated."] * MIN_CONTEXTS)
    assert expand(EVERYDAY, encoder, "lit bars", frozenset({"lit"}), lambda term, rest: plain).hits == ()


def test_common_word_without_plain_senses_is_still_skipped(encoder):
    assert expand({"quiet": [("Secret.", "wiktionary")]}, encoder, "quiet bar", frozenset({"quiet"})).hits == ()


def test_real_words_are_never_fuzzy_matched(encoder):
    lexicon = {"handouts": [("Gifts of money.", "wiktionary")], "boujee": [("Fancy.", "wiktionary")]}
    assert spot_slang(lexicon, "chill hangouts", frozenset()) == []
    assert spot_slang(lexicon, "boujie hangouts", frozenset()) == ["boujee"]


def test_base_forms_and_dropped_g_are_looked_up_preferring_wiktionary():
    lexicon = {
        "vibe": [("Atmosphere.", "wiktionary")],
        "poppin": [("What's up.", "urban_dictionary")],
        "popping": [("Lively.", "wiktionary")],
    }
    assert spot_slang(lexicon, "good vibes, poppin bar", frozenset()) == ["vibe", "popping"]


def test_phrases_match_by_base_form():
    lexicon = {"hit different": [("To affect deeply.", "wiktionary")]}
    assert spot_slang(lexicon, "ramen that hits different", frozenset()) == ["hit different"]


def test_contractions_are_not_slang():
    assert spot_slang({"isnt": [("Something lacking.", "wiktionary")]}, "place that isnt loud", frozenset()) == []


def test_plain_words_stop_at_a_negation():
    assert plain_words("Fancy or good-looking, without connotations of snobbery.") == ["fancy", "good", "look"]


def test_a_sense_that_adds_no_new_word_is_not_a_hit(encoder):
    assert expand({"trendy": [("A trendy person.", "wiktionary")]}, encoder, "trendy cafe").hits == ()


def test_common_words_are_never_fuzzy_matched_even_if_rare_in_english():
    lexicon = {"birra": [("A gag.", "urban_dictionary")], "gochi": [("Good look.", "urban_dictionary")]}
    assert spot_slang(lexicon, "birria tacos, mochi", frozenset({"birria", "mochi"})) == []


def test_contraction_pieces_and_single_letters_are_not_slang():
    lexicon = {t: [("An exceptional specimen.", "wiktionary"), ("A letter.", "literal")] for t in "sdxu"}
    assert spot_slang(lexicon, "he's chill, I'd go, x u", frozenset("sdxu")) == []


def test_review_context_outweighs_the_anchor(monkeypatch):
    # "dimly lit": the anchor leans to the slang sense, the review sentences clearly to the plain one.
    senses = [("Food and fun.", "wiktionary"), ("Dim lamps.", "literal")]
    monkeypatch.setattr(expand_module, "SENSE_ANCHOR", "food fun")
    enc = SpellingEncoder()
    assert choose_sense(enc, "dimly lit bar", senses) == senses[0]
    assert choose_sense(enc, "dimly lit bar", senses, enc.encode(["dim lamps", "dim lamps here"] * 10)) == senses[1]


def test_a_few_review_sentences_do_not_vote(monkeypatch):
    # "go crazy" is in 12 reviews, nearly all meaning "go mad": too few to outvote the dictionary.
    senses = [("Food and fun.", "wiktionary"), ("Dim lamps.", "literal")]
    monkeypatch.setattr(expand_module, "SENSE_ANCHOR", "food fun")
    enc = SpellingEncoder()
    assert choose_sense(enc, "dimly lit bar", senses, enc.encode(["dim lamps"] * (MIN_CONTEXTS - 1))) == senses[0]


def test_slang_phrases_may_hold_a_stopword_only_with_a_wiktionary_slang_sense():
    excellent = [("To be excellent.", "wiktionary")]
    assert spot_slang({"go crazy": excellent}, "dumplings that go crazy", frozenset()) == ["go crazy"]
    assert spot_slang({"go out": [("To party.", "urban_dictionary")]}, "place to go out", frozenset()) == []
    # Linking words never make a phrase: "a bomb view", "go on a date".
    assert spot_slang({"a bomb": excellent}, "a bomb view", frozenset()) == []
    assert spot_slang({"go on": excellent}, "somewhere to go on a date", frozenset()) == []


def test_a_phrase_is_tagged_by_its_first_word():
    # "go hard": "go" is the verb, so the verb sense fits even though "hard" isn't one.
    go_hard = {"go hard": [("To be excellent.", "wiktionary"), ("Used other than figuratively.", "literal")]}
    assert expand(go_hard, None, "tacos that go hard").hits[0].meaning == "To be excellent."


def test_senses_must_fit_how_the_query_uses_the_word():
    # Right before a noun the word describes it: no "To ..." or "A person who ..." senses.
    boujee = {"boujee": [("A person who acts fancy.", "wiktionary"), ("Fancy and upscale.", "wiktionary")]}
    assert expand(boujee, None, "boujee brunch").hits[0].meaning == "Fancy and upscale."
    lit = {"lit": [("To set on fire.", "literal"), ("Exciting and lively.", "wiktionary")]}
    assert expand(lit, None, "lit bars", frozenset({"lit"})).hits[0].meaning == "Exciting and lively."
    # Used as a verb, verb senses are fine.
    slap = {"slap": [("To be excellent.", "wiktionary"), ("A blow.", "literal")]}
    assert expand(slap, None, "brunch spots that slap", frozenset({"slap"})).hits[0].meaning == "To be excellent."
    # If no sense fits, all of them stay in the running.
    assert expand({"grub": [("To dig.", "wiktionary")]}, None, "grub spots").hits[0].meaning == "To dig."


def test_contractions_typed_without_an_apostrophe_are_not_slang():
    lexicon = {"s": [("The latest news.", "wiktionary")], "fire": [("Amazing.", "wiktionary")]}
    assert spot_slang(lexicon, "brunch thats fire", frozenset()) == ["fire"]  # spaCy: "thats" -> "s"


def test_part_of_speech_is_tagged_from_the_search_as_typed():
    # "that's fire": fire is a noun after "is", not a verb after "thats".
    fire = {"fire": [("To begin cooking an order.", "wiktionary"), ("Amazing.", "wiktionary")]}
    assert expand(fire, None, "brunch that's fire").hits[0].meaning == "Amazing."


@pytest.mark.parametrize("sense", ["One thousand US dollars.", "One of the best.", "A good one.", "To a great degree."])
def test_only_person_and_verb_senses_are_filtered(sense):
    assert _fits(sense, "ADJ", True)


@pytest.mark.parametrize(
    "sense",
    ["A person who acts fancy.", "Someone who brags.", "One who brags.", "One whose job is to brag.", "To eat."],
)
def test_person_and_verb_senses_need_the_right_part_of_speech(sense):
    assert not _fits(sense, "ADJ", True)


def test_contexts_rank_by_the_search_without_the_words_typed_for_the_term():
    seen = []

    def contexts(term, rest):
        seen.append((term, rest))

    lexicon = {"popping": [("Lively.", "wiktionary")], "low key": [("Quiet.", "wiktionary")]}
    expand(lexicon, None, "poppin brunch, low key bar", contexts=contexts)
    expand(lexicon, None, "poppin", contexts=contexts)  # nothing left: the search as is
    assert seen == [("popping", "brunch bar"), ("low key", "brunch bar"), ("popping", "poppin")]
