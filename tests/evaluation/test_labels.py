import pandas as pd
import pytest

from vibecheck.evaluation import metrics
from vibecheck.evaluation.metrics import LABEL_COLUMNS, RUN_COLUMNS, labeling_sheet, read_labels, run_systems
from vibecheck.schema import GraderCard


def test_sheet_hides_the_system_and_has_one_row_per_pair(index, test_set):
    runs = run_systems(index, test_set, ["S1", "S2"])
    sheet = labeling_sheet(index, runs, test_set, n_queries=2, k=5)
    assert "system" not in sheet.columns and not sheet.duplicated(["query_id", "gmap_id"]).any()


@pytest.mark.parametrize("grade", [4, 2.5, -1])
def test_read_labels_rejects_bad_grades(tmp_path, grade):
    pd.DataFrame({"query_id": ["q"], "gmap_id": ["x"], "labeler": ["J"], "grade": [grade]}).to_csv(tmp_path / "l.csv")
    with pytest.raises(ValueError):
        read_labels(tmp_path / "l.csv")


def test_read_labels_rejects_a_pasted_twice_export_or_a_blank_labeler(tmp_path):
    twice = pd.DataFrame({"query_id": ["q", "q"], "gmap_id": ["x", "x"], "labeler": ["J", "J"], "grade": [1, 1]})
    twice.to_csv(tmp_path / "twice.csv")
    with pytest.raises(ValueError, match="twice"):
        read_labels(tmp_path / "twice.csv")
    blank = pd.DataFrame({"query_id": ["q"], "gmap_id": ["x"], "labeler": [None], "grade": [1]})
    blank.to_csv(tmp_path / "blank.csv")
    with pytest.raises(ValueError, match="labeler"):
        read_labels(tmp_path / "blank.csv")


def test_read_labels_keeps_ids_as_text(tmp_path):
    pd.DataFrame({"query_id": ["007"], "gmap_id": ["0x1"], "labeler": ["J"], "grade": [2]}).to_csv(tmp_path / "l.csv")
    assert read_labels(tmp_path / "l.csv")["query_id"].tolist() == ["007"]


@pytest.fixture
def cards(monkeypatch):
    seen = []

    def fake_card(index, gmap_id, gloss):
        seen.append((gmap_id, gloss))
        price = None if gmap_id == "b" else "$$$$"
        return GraderCard(gmap_id, f"Name {gmap_id}", "Steak house", price, (f"loud {gmap_id}", f"tasty {gmap_id}"))

    monkeypatch.setattr(metrics, "grader_card", fake_card)
    return seen


def _runs():
    rows = [
        ("q001", "S1", 1, "a", 1.0),
        ("q001", "S1", 2, "b", 0.9),
        ("q001", "S1", 3, "far", 0.8),  # beyond k=2
        ("q001", "S2", 1, "b", 1.0),  # overlaps S1
        ("q001", "S2", 2, "c", 0.9),
        ("q002", "S1", 1, "a", 1.0),  # same place, other query: its own row
        ("q003", "S1", 1, "z", 1.0),  # beyond n_queries
    ]
    return pd.DataFrame(rows, columns=RUN_COLUMNS)


def test_sheet_pools_top_k_deduped_with_an_empty_grade_column(index, test_set, cards):
    sheet = labeling_sheet(index, _runs(), test_set.iloc[:2], n_queries=20, k=2)  # fewer rows than n_queries: all
    assert list(sheet.columns) == ["query_id", "gmap_id", "gloss", "card_text", "grade"]  # gloss only, like the judge
    assert sheet["grade"].isna().all()
    assert sorted(zip(sheet["query_id"], sheet["gmap_id"], strict=True)) == [
        ("q001", "a"),
        ("q001", "b"),
        ("q001", "c"),
        ("q002", "a"),
    ]
    assert sheet["query_id"].is_monotonic_increasing  # each query's rows together


def test_sheet_samples_n_queries_at_random_reproducibly(index, test_set, cards):
    runs = pd.DataFrame([(q, "S1", 1, "a", 1.0) for q in test_set["query_id"]], columns=RUN_COLUMNS)
    picked = set(labeling_sheet(index, runs, test_set, n_queries=2, k=1)["query_id"])
    again = set(labeling_sheet(index, runs, test_set.iloc[::-1], n_queries=2, k=1)["query_id"])
    assert len(picked) == 2 and picked == again
    assert picked != {"q001", "q002"}  # not just the lowest ids


def test_sheet_card_gets_the_gloss_and_shows_what_the_grader_sees(index, test_set, cards):
    sheet = labeling_sheet(index, _runs(), test_set.iloc[:1], n_queries=1, k=2)
    assert {gloss for _, gloss in cards} == {"an upscale, fancy restaurant for dinner"}
    texts = dict(zip(sheet["gmap_id"], sheet["card_text"], strict=True))
    assert texts["a"] == "Name a (Steak house, $$$$)\n- loud a\n- tasty a"
    assert texts["b"] == "Name b (Steak house)\n- loud b\n- tasty b"


def test_sheet_is_seeded(index, test_set, cards):
    first = labeling_sheet(index, _runs(), test_set, n_queries=2, k=2)
    second = labeling_sheet(index, _runs(), test_set, n_queries=2, k=2)
    pd.testing.assert_frame_equal(first, second)


def test_read_labels_round_trip_with_blank_grade(tmp_path):
    frame = pd.DataFrame(
        {"query_id": ["q1", "q1"], "gmap_id": ["x", "y"], "labeler": ["J", "J"], "grade": [3, None], "note": ["a", "b"]}
    )
    frame.to_csv(tmp_path / "l.csv")  # keeps the pandas index column
    labels = read_labels(tmp_path / "l.csv")
    assert list(labels.columns) == LABEL_COLUMNS
    assert labels["grade"].iloc[0] == 3 and pd.isna(labels["grade"].iloc[1])


def test_read_labels_rejects_non_numeric_grade(tmp_path):
    pd.DataFrame({"query_id": ["q"], "gmap_id": ["x"], "labeler": ["J"], "grade": ["high"]}).to_csv(tmp_path / "l.csv")
    with pytest.raises(ValueError):
        read_labels(tmp_path / "l.csv")
