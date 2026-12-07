import pandas as pd
import pytest

from vibecheck.features.sentiment import build_sentiment, run_job


def fake_classify(texts: list[str]) -> list[str]:
    """Negative if the sentence says "not" or "slow", positive otherwise."""
    return ["negative" if "not" in t.lower() or "slow" in t.lower() else "positive" for t in texts]


def test_labels_align_with_sentence_ids(index):
    out = build_sentiment(
        index.sentences, classify=lambda ts: ["negative" if "not" in t.lower() else "positive" for t in ts]
    )
    assert out["sentence_id"].tolist() == list(range(16)) and out.loc[1, "label"] == "negative"


def test_each_label_matches_its_own_sentence(index):
    out = build_sentiment(index.sentences, fake_classify, batch_size=3)
    assert out["label"].tolist() == fake_classify(index.sentences["text"].tolist())
    assert list(out.columns) == ["sentence_id", "label"]


def test_batch_size_does_not_change_the_result(index):
    pd.testing.assert_frame_equal(
        build_sentiment(index.sentences, fake_classify, batch_size=5), build_sentiment(index.sentences, fake_classify)
    )


def test_classify_sees_batches_no_bigger_than_batch_size(index):
    sizes = []
    build_sentiment(index.sentences, lambda ts: sizes.append(len(ts)) or fake_classify(ts), batch_size=5)
    assert sizes == [5, 5, 5, 1]


def test_rows_must_follow_sentence_ids(index):
    with pytest.raises(ValueError, match="sentence_id"):
        build_sentiment(index.sentences.iloc[::-1], fake_classify)


@pytest.mark.parametrize("bad", [lambda ts: ["happy"] * len(ts), lambda ts: ["positive"] * (len(ts) - 1)])
def test_unknown_or_missing_labels_are_an_error(index, bad):
    with pytest.raises(ValueError, match="classify"):
        build_sentiment(index.sentences, bad)


def test_no_sentences_gives_an_empty_table(index):
    out = build_sentiment(index.sentences.iloc[:0], fake_classify)
    assert out.empty and list(out.columns) == ["sentence_id", "label"]


def test_job_skips_existing_output(tmp_path):
    out = tmp_path / "s.parquet"
    pd.DataFrame({"sentence_id": [0], "label": ["neutral"]}).to_parquet(out)
    # A sentences file that doesn't exist: if the skip ever broke, this fails fast instead of loading the real model.
    assert run_job(out, sentences_path=tmp_path / "sentences.parquet", classify=fake_classify) == "skipped"
    assert pd.read_parquet(out)["label"].tolist() == ["neutral"]


def test_job_builds_then_skips_then_rebuilds(tmp_path, index):
    index.sentences.to_parquet(tmp_path / "sentences.parquet")
    out = tmp_path / "s.parquet"
    assert run_job(out, sentences_path=tmp_path / "sentences.parquet", classify=fake_classify) == "built"
    pd.testing.assert_frame_equal(pd.read_parquet(out), build_sentiment(index.sentences, fake_classify))
    assert run_job(out, sentences_path=tmp_path / "sentences.parquet", classify=fake_classify) == "skipped"
    assert run_job(out, force=True, sentences_path=tmp_path / "sentences.parquet", classify=fake_classify) == "built"
    assert not list(tmp_path.glob("*.part"))


def test_missing_sentences_says_where_to_get_them(tmp_path):
    with pytest.raises(FileNotFoundError, match="build_sentences"):
        run_job(tmp_path / "s.parquet", sentences_path=tmp_path / "nope.parquet", classify=fake_classify)
