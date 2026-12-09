import pandas as pd
import pytest


def _rows(prefix: str, n: int, kind: str = "slang") -> pd.DataFrame:
    return pd.DataFrame({"text": [f"{prefix} search {i}" for i in range(n)], "gloss": f"{prefix} gloss", "kind": kind})


@pytest.fixture
def hand():
    return _rows("hand", 14)


@pytest.fixture
def drafts():
    return _rows("draft", 70, "mixed")


@pytest.fixture
def tags():
    return _rows("tag", 16, "plain")
