import pandas as pd
import pytest

from vibecheck.evaluation import test_set as ts_module
from vibecheck.evaluation.tag_queries import TAG_QUERIES, tag_test_queries
from vibecheck.evaluation.test_set import TEST_SET_COLUMNS, build_test_set


def test_builds_100_queries_split_25_75(hand, drafts, tags):
    ts = build_test_set(hand, drafts, tags)
    assert len(ts) == 100 and ts["query_id"].tolist()[:2] == ["q001", "q002"]
    assert ts["split"].value_counts().to_dict() == {"test": 75, "practice": 25}
    assert ts["gloss"].str.len().min() > 0 and set(ts["kind"]) <= {"slang", "plain", "mixed"}


def test_split_is_reproducible(hand, drafts, tags):
    assert build_test_set(hand, drafts, tags).equals(build_test_set(hand, drafts, tags))


def test_tag_queries_are_reworded():
    texts = {q["plain"] for q in TAG_QUERIES} | {q["slang"] for q in TAG_QUERIES}
    assert "trendy popular new spot" in texts and "poppin spot everyone is hyped about" in texts
    assert not any("cheap" in t for t in texts)
    tags = tag_test_queries()
    assert len(tags) == 16 and tags["gloss"].str.len().min() > 0


def test_tag_glosses_never_contain_the_slang_word():
    tags = tag_test_queries()
    assert tags["kind"].tolist() == ["plain"] * 8 + ["slang"] * 8 and set(tags["source"]) == {"tag"}
    assert "boujee" not in " ".join(tags["gloss"]).lower() and "bae" not in " ".join(tags["gloss"]).lower().split()


def test_ids_and_sources_follow_tags_hand_drafts(hand, drafts, tags):
    ts = build_test_set(hand, drafts, tags.assign(source="x"))
    assert ts.columns.tolist() == TEST_SET_COLUMNS
    assert ts["query_id"].tolist() == [f"q{i:03d}" for i in range(1, 101)]
    assert ts["source"].tolist() == ["tag"] * 16 + ["hand"] * 14 + ["llm"] * 70
    assert ts["text"].iloc[16] == "hand search 0"


def test_rejects_wrong_count(hand, drafts, tags):
    with pytest.raises(ValueError, match="100"):
        build_test_set(hand, drafts.iloc[:-1], tags)


def test_rejects_blank_gloss(hand, drafts, tags):
    with pytest.raises(ValueError, match="gloss"):
        build_test_set(hand.assign(gloss=["  "] + ["ok"] * 13), drafts, tags)


def test_rejects_bad_kind(hand, drafts, tags):
    with pytest.raises(ValueError, match="kind"):
        build_test_set(hand.assign(kind="weird"), drafts, tags)


def test_rejects_duplicate_text(hand, drafts, tags):
    with pytest.raises(ValueError, match="repeat"):
        build_test_set(hand.assign(text=[" TAG search 0 "] + hand["text"].tolist()[1:]), drafts, tags)


def _write_inputs(tmp_path, hand, drafts):
    hand.to_json(tmp_path / "hand.jsonl", orient="records", lines=True)
    drafts.to_json(tmp_path / "drafts.jsonl", orient="records", lines=True)
    return tmp_path / "hand.jsonl", tmp_path / "drafts.jsonl", tmp_path / "test_set.parquet"


def test_build_cli_writes_then_refuses_overwrite(tmp_path, hand, drafts, monkeypatch):
    monkeypatch.setattr(
        ts_module,
        "tag_test_queries",
        lambda: pd.DataFrame(
            {"text": [f"tag search {i}" for i in range(16)], "gloss": "g", "kind": "plain", "source": "tag"}
        ),
    )
    h, d, out = _write_inputs(tmp_path, hand, drafts)
    assert ts_module.build_frozen(h, d, out) == 0
    assert len(pd.read_parquet(out)) == 100 and not out.with_suffix(".parquet.part").exists()
    before = out.read_bytes()
    assert ts_module.build_frozen(h, d, out) == 1 and out.read_bytes() == before
    assert ts_module.build_frozen(h, d, out, force=True) == 0


def test_build_cli_names_missing_input(tmp_path, hand, drafts):
    h, d, out = _write_inputs(tmp_path, hand, drafts)
    h.unlink()
    with pytest.raises(FileNotFoundError, match="hand.jsonl"):
        ts_module.build_frozen(h, d, out)


@pytest.mark.parametrize("col", ["gloss", "text"])
def test_rejects_missing_value(hand, drafts, tags, col):
    bad = hand.copy()
    bad[col] = bad[col].astype(object)
    bad.loc[0, col] = None
    with pytest.raises(ValueError, match=col):
        build_test_set(bad, drafts, tags)


def test_real_tag_queries_do_not_collide_with_fixtures(hand, drafts):
    assert len(build_test_set(hand, drafts, tag_test_queries())) == 100


def test_build_cli_keeps_numeric_looking_text_as_strings(tmp_path, hand, drafts, monkeypatch):
    monkeypatch.setattr(
        ts_module,
        "tag_test_queries",
        lambda: pd.DataFrame({"text": [f"tag search {i}" for i in range(16)], "gloss": "g", "kind": "plain"}),
    )
    h, d, out = _write_inputs(tmp_path, hand.assign(text=[str(2024 + i) for i in range(14)]), drafts)
    assert ts_module.build_frozen(h, d, out) == 0
    assert "2024" in pd.read_parquet(out)["text"].tolist()
