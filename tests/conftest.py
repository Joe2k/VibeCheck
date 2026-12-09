import pytest

from vibecheck import llm
from vibecheck.data.sentences import load_nlp
from vibecheck.search import rerank
from vibecheck.testing import (
    GRADES,
    LEXICON,
    TEST_SET,
    FakeCrossEncoder,
    FakeEncoder,
    fake_index,
    write_fixture_files,
)


@pytest.fixture(autouse=True)
def no_network(monkeypatch, tmp_path):
    """No test can call OpenRouter (or spend money), or read replies from the real data/llm_cache/."""

    def offline(model: str, prompt: str) -> str:
        raise llm.LLMError("tests don't call the network")

    monkeypatch.setattr(llm, "_post", offline)
    monkeypatch.setitem(llm.complete.__kwdefaults__, "cache_dir", tmp_path / "llm_cache")


@pytest.fixture(autouse=True)
def fake_reranker(monkeypatch):
    """S6 uses FakeCrossEncoder in every test, never the real ~90 MB model."""
    monkeypatch.setattr(rerank, "load_reranker", FakeCrossEncoder)


@pytest.fixture
def nlp():
    return load_nlp()


@pytest.fixture
def index():
    return fake_index()


@pytest.fixture
def encoder():
    return FakeEncoder()


@pytest.fixture
def lexicon():
    return {term: list(senses) for term, senses in LEXICON.items()}


@pytest.fixture
def test_set():
    return TEST_SET.copy()


@pytest.fixture
def grades():
    return GRADES.copy()


@pytest.fixture(name="write_fixture_files")
def write_fixture_files_fixture():
    """write_fixture_files(folder, skip=[...]) -> IndexPaths: the fixture world saved as parquet / npy / pkl."""
    return write_fixture_files
