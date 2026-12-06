import numpy as np
import pytest

from vibecheck.features.embeddings import build_embeddings, run_job


def test_embeddings_are_float16_unit_rows(index, encoder):
    emb = build_embeddings(index.sentences, encoder, batch_size=4)
    assert emb.shape == (16, 8) and emb.dtype == np.float16
    assert np.allclose(np.linalg.norm(emb.astype(np.float32), axis=1), 1, atol=1e-2)


def test_row_i_is_sentence_i(index, encoder):
    assert np.array_equal(build_embeddings(index.sentences, encoder, batch_size=3), index.embeddings)


def test_batch_size_does_not_change_the_result(index, encoder):
    assert np.array_equal(
        build_embeddings(index.sentences, encoder, batch_size=5), build_embeddings(index.sentences, encoder)
    )


def test_rows_must_follow_sentence_ids(index, encoder):
    with pytest.raises(ValueError, match="sentence_id"):
        build_embeddings(index.sentences.iloc[::-1], encoder)


def test_job_skips_existing_output(tmp_path, encoder):
    out = tmp_path / "e.npy"
    np.save(out, np.zeros((1, 8)))
    # A sentences file that doesn't exist: if the skip ever broke, this fails fast instead of running the real job.
    assert run_job(out, force=False, sentences_path=tmp_path / "sentences.parquet", encoder=encoder) == "skipped"
    assert np.array_equal(np.load(out), np.zeros((1, 8)))


def test_job_builds_then_skips_then_rebuilds(tmp_path, index, encoder):
    index.sentences.to_parquet(tmp_path / "sentences.parquet")
    out = tmp_path / "e.npy"
    assert run_job(out, sentences_path=tmp_path / "sentences.parquet", encoder=encoder) == "built"
    assert np.array_equal(np.load(out), build_embeddings(index.sentences, encoder))
    assert run_job(out, sentences_path=tmp_path / "sentences.parquet", encoder=encoder) == "skipped"
    assert run_job(out, force=True, sentences_path=tmp_path / "sentences.parquet", encoder=encoder) == "built"
    assert not list(tmp_path.glob("*.part"))


def test_missing_sentences_says_where_to_get_them(tmp_path, encoder):
    with pytest.raises(FileNotFoundError, match="build_sentences"):
        run_job(tmp_path / "e.npy", sentences_path=tmp_path / "nope.parquet", encoder=encoder)
