from pathlib import Path

import pytest

from vibecheck.schema import Expansion
from vibecheck.slang.expand import choose_sense, expand, plain_words, spot_slang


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
    assert spot_slang({"dim sum": [("x", "wiktionary")]}, "dim sum", frozenset({"dim", "sum"})) == []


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
