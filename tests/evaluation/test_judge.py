import pandas as pd

from vibecheck.config import GRADER_RETRY, JUDGE_BATCH, MODELS
from vibecheck.evaluation.judge import grader_card, judge, parse_grades
from vibecheck.llm import LLMError


def test_card_is_neutral(index):
    card = grader_card(index, "p_cozy", "a cozy, comfortable cafe")
    assert card.sentences[0] == "Super cozy spot with comfy couches." and not hasattr(card, "vibe_tags")


def test_card_has_place_details_and_keeps_negative_sentences(index):
    card = grader_card(index, "p_cozy", "not cozy, too loud")
    assert (card.name, card.category, card.price) == ("Cozy Corner Cafe", "Cafe", "$")
    assert len(card.sentences) == 3 and "Not cozy at all on weekends, way too loud." in card.sentences


def test_judge_parses_grades(index, test_set):
    pairs = pd.DataFrame({"query_id": ["q001", "q001"], "gmap_id": ["p_fancy", "p_taco"]})
    out = judge(index, pairs, test_set, complete_fn=lambda m, p: "1: 3\n2: 0")
    assert out["grade"].tolist() == [3, 0] and out["model"].iloc[0] == MODELS["grader"]


def test_junk_reply_is_retried_once_then_nan(index, test_set):
    calls = []
    out = judge(
        index,
        pd.DataFrame({"query_id": ["q001"], "gmap_id": ["p_fancy"]}),
        test_set,
        complete_fn=lambda m, p: calls.append(p) or "grade: high",
    )
    assert len(calls) == 2 and out["grade"].isna().all()
    assert calls[1].endswith(GRADER_RETRY) and not calls[0].endswith(GRADER_RETRY)


def test_prompt_shows_search_gloss_and_numbered_cards(index, test_set):
    seen = []
    pairs = pd.DataFrame({"query_id": ["q001", "q001"], "gmap_id": ["p_fancy", "p_taco"]})
    judge(index, pairs, test_set, complete_fn=lambda m, p: seen.append(p) or "1: 3\n2: 0")
    prompt = seen[0]
    assert "boujee dinner spot" in prompt and "an upscale, fancy restaurant for dinner" in prompt
    assert "1. Gilded Steakhouse (Steak house, $$$$)" in prompt and "2. Taco Corner" in prompt
    assert "q001" not in prompt and "S4" not in prompt


def test_a_partial_reply_keeps_what_parsed(index, test_set):
    replies = iter(["1: 2", "nope"])
    pairs = pd.DataFrame({"query_id": ["q001", "q001"], "gmap_id": ["p_fancy", "p_taco"]})
    out = judge(index, pairs, test_set, complete_fn=lambda m, p: next(replies))
    assert out["grade"].iloc[0] == 2 and out["grade"].isna().iloc[1]


def test_llm_errors_become_nan(index, test_set):
    def boom(m, p):
        raise LLMError("down")

    out = judge(index, pd.DataFrame({"query_id": ["q001"], "gmap_id": ["p_fancy"]}), test_set, complete_fn=boom)
    assert out["grade"].isna().all()


def test_pairs_are_batched_per_query(index, test_set):
    calls = []
    ids = ["p_cozy", "p_study", "p_fancy", "p_taco", "p_dive", "p_lounge"] * 2
    pairs = pd.DataFrame({"query_id": ["q001"] * 12 + ["q002"], "gmap_id": ids + ["p_cozy"]})
    pairs = pairs.drop_duplicates()

    def fake(m, p):
        calls.append(p)
        return "\n".join(f"{i}: 1" for i in range(1, JUDGE_BATCH + 1))

    out = judge(index, pairs, test_set, complete_fn=fake)
    assert len(out) == 7 and len(calls) == 2 and out["grade"].eq(1).all()
    assert out["query_id"].tolist() == ["q001"] * 6 + ["q002"]


def test_parse_grades_ignores_out_of_range_lines():
    assert parse_grades("1: 3\n2) 1\n3 - 2\n4: 5\n9: 2\nsure! 1: 0", 3) == {1: 3, 2: 1, 3: 2}
