import pandas as pd
import pytest

from vibecheck.config import MODELS
from vibecheck.llm import LLMError, complete
from vibecheck.slang.rewrite import rewrite, rewrite_all


def test_rewrite_uses_the_llm_reply():
    assert rewrite("boujee dinner spot", complete_fn=lambda m, p: " a fancy restaurant \n") == "a fancy restaurant"


def test_rewrite_falls_back_to_the_query_on_failure():
    def boom(m, p):
        raise LLMError("down")

    assert rewrite("boujee dinner spot", complete_fn=boom) == "boujee dinner spot"


def test_rewrite_asks_the_rewriter_model_with_the_query_in_the_prompt():
    seen = {}

    def fake(model, prompt):
        seen.update(model=model, prompt=prompt)
        return "x"

    rewrite("burger that slaps", complete_fn=fake)
    assert seen["model"] == MODELS["rewriter"]
    assert seen["prompt"].startswith("Rewrite this search") and seen["prompt"].endswith("burger that slaps")


@pytest.mark.parametrize(
    "reply,expected",
    [
        ('"a fancy restaurant"', "a fancy restaurant"),
        ("\n\n  upscale dinner restaurant\nHope this helps!", "upscale dinner restaurant"),
        ("`cozy cafe`", "cozy cafe"),
        ('""', "boujee dinner spot"),
    ],
)
def test_rewrite_cleans_the_reply(reply, expected):
    assert rewrite("boujee dinner spot", complete_fn=lambda m, p: reply) == expected


@pytest.mark.parametrize("query", ["", "   "])
def test_blank_queries_skip_the_llm(query):
    def never(m, p):
        raise AssertionError("called the LLM")

    assert rewrite(query, complete_fn=never) == query


def test_rewrite_is_served_from_the_cache_on_rerun(tmp_path):
    calls = []

    def cached(model, prompt):
        return complete(model, prompt, transport=lambda m, p: calls.append(p) or "fancy restaurant", cache_dir=tmp_path)

    assert rewrite("boujee dinner spot", complete_fn=cached) == "fancy restaurant"
    assert rewrite("boujee dinner spot", complete_fn=cached) == "fancy restaurant"
    assert len(calls) == 1


def test_rewrite_all_calls_each_search_once_and_reports(test_set, capsys):
    calls = []

    def fake(model, prompt):
        calls.append(prompt)
        if "slaps" in prompt:
            raise LLMError("down")
        return "plain"

    rewrite_all(pd.concat([test_set, test_set.head(1)]), complete_fn=fake)
    assert len(calls) == 5
    assert "rewrote 5 searches; 1 came back unchanged" in capsys.readouterr().out
