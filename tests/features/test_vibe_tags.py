import pandas as pd
import pytest

from vibecheck.features.vibe_tags import build_vibe_tags, pick, run_job


def test_pick_prefers_tagged_then_most_reviewed():
    places = pd.DataFrame(
        {
            "name": ["a", "b", "c"],
            "group": ["bar", "bar", "bar"],
            "atmosphere": [["Trending"], [], ["Trending"]],
            "num_of_reviews": [10, 999, 50],
        }
    )
    assert pick(places, "bar", "Trending")["name"] == "c"
    assert pick(places, "bar", "Historic")["name"] == "b"  # no place has the tag: most reviewed


def test_one_row_per_place_with_at_most_5_phrases():
    reviews = pd.DataFrame({"gmap_id": ["a", "a", "b"], "text": ["x", "y", "z"]})
    tags = build_vibe_tags(reviews, extract=lambda texts: [f"t{i}" for i in range(7)])
    assert len(tags) == 2 and tags["phrases"].map(len).max() == 5


def test_sorted_rows_and_extract_gets_that_places_texts():
    reviews = pd.DataFrame({"gmap_id": ["b", "a", "b"], "text": ["b1", "a1", "b2"]})
    seen = {}

    def extract(texts):
        assert isinstance(texts, list)
        seen[tuple(texts)] = 1
        return [texts[0]]

    tags = build_vibe_tags(reviews, extract)
    assert list(tags.columns) == ["gmap_id", "phrases"]
    assert tags["gmap_id"].tolist() == ["a", "b"]
    assert set(seen) == {("a1",), ("b1", "b2")}


def test_empty_reviews_keep_columns():
    tags = build_vibe_tags(pd.DataFrame({"gmap_id": [], "text": []}), extract=lambda t: ["x"])
    assert list(tags.columns) == ["gmap_id", "phrases"] and tags.empty


def test_run_job_skips_then_force_rebuilds(tmp_path):
    src, out = tmp_path / "reviews.parquet", tmp_path / "vibe_tags.parquet"
    pd.DataFrame({"gmap_id": ["a", "a", "b"], "text": ["x", "y", "z"]}).to_parquet(src)
    assert "wrote" in run_job(src, out, extract=lambda t: ["one"])
    assert pd.read_parquet(out)["phrases"].map(list).tolist() == [["one"], ["one"]]
    assert not out.with_name(out.name + ".part").exists()
    assert "exists" in run_job(src, out, extract=lambda t: ["two"])
    assert pd.read_parquet(out)["phrases"].map(list).iloc[0] == ["one"]
    run_job(src, out, force=True, extract=lambda t: ["two"])
    assert pd.read_parquet(out)["phrases"].map(list).iloc[0] == ["two"]


def test_run_job_missing_input_names_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="reviews.parquet.*Drive"):
        run_job(tmp_path / "reviews.parquet", tmp_path / "out.parquet", extract=lambda t: [])


def test_blank_texts_dropped_cap_newest_and_empty_place_has_no_row(monkeypatch):
    monkeypatch.setattr("vibecheck.features.vibe_tags.VIBE_MAX_REVIEWS", 2)
    reviews = pd.DataFrame(
        {
            "gmap_id": ["a"] * 5 + ["b"],
            "time": [1, 5, 3, 4, 2, 9],
            "text": ["t1", "t5", None, "t4", "t2", "  "],
        }
    )
    seen = []
    tags = build_vibe_tags(reviews, extract=lambda texts: seen.append(texts) or ["p"])
    assert seen == [["t5", "t4"]] and tags["gmap_id"].tolist() == ["a"]
