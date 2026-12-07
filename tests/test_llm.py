import json

import httpx
import pytest

from vibecheck import llm
from vibecheck.llm import LLMError, complete

REAL_POST = llm._post  # captured before conftest swaps it for the offline stub


def test_second_call_is_served_from_cache(tmp_path):
    calls = []

    def t(m, p):
        calls.append(p)
        return "hi"

    assert complete("m", "p", transport=t, cache_dir=tmp_path) == "hi"
    assert complete("m", "p", transport=t, cache_dir=tmp_path) == "hi"
    assert len(calls) == 1


def test_failures_raise_and_are_not_cached(tmp_path):
    def boom(m, p):
        raise httpx.ConnectError("down")

    with pytest.raises(LLMError):
        complete("m", "p", transport=boom, cache_dir=tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("empty", [None, "", "  \n"])
def test_empty_replies_raise_and_are_not_cached(tmp_path, empty):
    with pytest.raises(LLMError):
        complete("m", "p", transport=lambda m, p: empty, cache_dir=tmp_path)
    assert not list(tmp_path.iterdir())
    assert complete("m", "p", transport=lambda m, p: "hi", cache_dir=tmp_path) == "hi"


def test_an_empty_reply_already_in_the_cache_is_asked_again(tmp_path):
    complete("m", "p", transport=lambda m, p: "hi", cache_dir=tmp_path)
    (cached,) = tmp_path.iterdir()
    cached.write_text(json.dumps({"model": "m", "prompt": "p", "reply": None}), encoding="utf-8")
    assert complete("m", "p", transport=lambda m, p: "fresh", cache_dir=tmp_path) == "fresh"


def test_cache_key_covers_model_and_prompt(tmp_path):
    complete("a", "p", transport=lambda m, p: "from a", cache_dir=tmp_path)
    assert complete("b", "p", transport=lambda m, p: "from b", cache_dir=tmp_path) == "from b"
    assert complete("a", "q", transport=lambda m, p: "q reply", cache_dir=tmp_path) == "q reply"
    files = sorted(tmp_path.iterdir())
    assert len(files) == 3
    assert {json.loads(f.read_text())["model"] for f in files} == {"a", "b"}


def test_junk_reply_is_cached_as_is(tmp_path):
    complete("m", "grade?", transport=lambda m, p: "grade: high", cache_dir=tmp_path)
    assert complete("m", "grade?", transport=lambda m, p: "2", cache_dir=tmp_path) == "grade: high"


class FakeResponse:
    def __init__(self, status: int, body: dict):
        self.status, self.body = status, body

    def raise_for_status(self) -> None:
        if self.status >= 400:
            req = httpx.Request("POST", llm.OPENROUTER_URL)
            raise httpx.HTTPStatusError("bad", request=req, response=httpx.Response(self.status, request=req))

    def json(self) -> dict:
        return self.body


@pytest.fixture
def fake_openrouter(monkeypatch):
    sent = {}

    def post(url, headers, json, timeout):
        sent.update(url=url, headers=headers, json=json)
        return sent.get("response", FakeResponse(200, {"choices": [{"message": {"content": "hello"}}]}))

    monkeypatch.setattr(llm, "load_dotenv", lambda path: None)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(llm.httpx, "post", post)
    return sent


def test_post_sends_one_user_message_with_the_key(fake_openrouter):
    assert REAL_POST("some/model", "hi there") == "hello"
    assert fake_openrouter["headers"]["Authorization"] == "Bearer test-key"
    assert fake_openrouter["json"] == {"model": "some/model", "messages": [{"role": "user", "content": "hi there"}]}


def test_post_without_a_key_raises(fake_openrouter, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY")
    with pytest.raises(LLMError, match="OPENROUTER_API_KEY"):
        REAL_POST("m", "p")


@pytest.mark.parametrize("response", [FakeResponse(429, {}), FakeResponse(200, {"error": "no choices"})])
def test_http_errors_and_malformed_replies_become_llm_errors(fake_openrouter, tmp_path, response):
    fake_openrouter["response"] = response
    with pytest.raises(LLMError):
        complete("m", "p", transport=REAL_POST, cache_dir=tmp_path)
    assert not list(tmp_path.iterdir())
