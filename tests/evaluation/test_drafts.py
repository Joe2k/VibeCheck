import json

from vibecheck.config import MODELS
from vibecheck.evaluation.test_set import draft_queries, save_drafts
from vibecheck.llm import LLMError


def test_parses_json_lines_and_skips_junk():
    reply = '{"text": "lowkey cafe", "gloss": "a quiet cafe", "kind": "slang"}\nnot json\n'
    df = draft_queries(n_batches=1, complete_fn=lambda m, p: reply)
    assert df[["text", "gloss", "kind"]].values.tolist() == [["lowkey cafe", "a quiet cafe", "slang"]]


def test_prompt_lists_no_slang_words():
    seen = []
    draft_queries(n_batches=1, complete_fn=lambda m, p: seen.append(p) or "")
    assert not any(w in seen[0].lower() for w in ["boujee", "lowkey", "bussin", "slaps", "goated"])


def test_one_call_per_batch_each_with_its_own_prompt():
    calls = []
    draft_queries(n_batches=3, complete_fn=lambda m, p: calls.append((m, p)) or "")
    assert [m for m, _ in calls] == [MODELS["drafter"]] * 3
    assert [("batch 1 of 3" in p, "batch 2 of 3" in p, "batch 3 of 3" in p) for _, p in calls] == [
        (True, False, False),
        (False, True, False),
        (False, False, True),
    ]
    assert all("cafes, restaurants or bars" in p for _, p in calls)


def test_bad_rows_and_duplicates_are_dropped_and_source_is_llm():
    reply = "\n".join(
        [
            "```json",
            '{"text": "Cozy cafe", "gloss": "a cozy cafe", "kind": "plain"},',
            '{"text": "cozy cafe", "gloss": "same again", "kind": "plain"}',
            '{"text": "vibey bar", "gloss": "", "kind": "slang"}',
            '{"text": "x", "gloss": "y", "kind": "weird"}',
            '["not", "a", "dict"]',
            "```",
        ]
    )
    df = draft_queries(n_batches=1, complete_fn=lambda m, p: reply)
    assert df.values.tolist() == [["Cozy cafe", "a cozy cafe", "plain", "llm"]]


def test_a_failed_batch_is_skipped_not_retried():
    calls = []

    def flaky(m, p):
        calls.append(p)
        if "batch 1 of 2" in p:
            raise LLMError("down")
        return '{"text": "goated tacos", "gloss": "the best tacos", "kind": "slang"}'

    assert draft_queries(n_batches=2, complete_fn=flaky)["text"].tolist() == ["goated tacos"]
    assert len(calls) == 2


def test_save_drafts_writes_json_lines(tmp_path):
    df = draft_queries(n_batches=1, complete_fn=lambda m, p: '{"text": "a", "gloss": "b", "kind": "plain"}')
    save_drafts(df, tmp_path / "eval" / "drafts_raw.jsonl")
    lines = (tmp_path / "eval" / "drafts_raw.jsonl").read_text().splitlines()
    assert [json.loads(line) for line in lines] == [{"text": "a", "gloss": "b", "kind": "plain", "source": "llm"}]
