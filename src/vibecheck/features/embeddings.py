"""Sentence embeddings for meaning search: float16, L2-normalized, row i = sentence_id i.

uv run python -m vibecheck.features.embeddings [--force]    # embeddings.npy (~8 h on a laptop CPU, minutes on a GPU)
"""

import functools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from vibecheck.config import EMBED_BATCH, EMBEDDINGS_PATH, MODELS, ROOT, SENTENCES_PATH
from vibecheck.schema import Encoder


@functools.cache
def load_encoder() -> Encoder:
    """The real sentence encoder. Downloads ~420 MB the first time."""
    from sentence_transformers import SentenceTransformer  # slow to import, and tests never need it

    return SentenceTransformer(MODELS["encoder"])


def build_embeddings(sentences: pd.DataFrame, encoder: Encoder, batch_size: int = 256) -> np.ndarray:
    """Encode `sentences["text"]` in batches. Row i of the result is sentence_id i.

    Batches hold sentences of similar length (longest first), so little of each batch is padding:
    about 2x faster on CPU than batching in sentence_id order.
    """
    if not np.array_equal(sentences["sentence_id"].to_numpy(), np.arange(len(sentences))):
        raise ValueError("sentences must be sorted by sentence_id, and the ids must be 0..n-1")
    texts = sentences["text"].tolist()
    order = np.argsort([-len(t) for t in texts], kind="stable")
    emb = None
    for start in tqdm(range(0, len(texts), batch_size), desc="embeddings", unit="batch", disable=len(texts) < 10_000):
        ids = order[start : start + batch_size]
        vecs = encoder.encode([texts[i] for i in ids], normalize_embeddings=True)
        if emb is None:  # filled in place: two float32 copies of 580k x 768 wouldn't fit on a laptop
            emb = np.empty((len(texts), vecs.shape[1]), dtype=np.float16)
        emb[ids] = vecs
    return emb if emb is not None else np.zeros((0, 0), dtype=np.float16)


def save_embeddings(emb: np.ndarray, path: Path) -> None:
    """np.save via a .part file, so a crash halfway never leaves a file that run_job would skip."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    with open(partial, "wb") as f:
        np.save(f, emb)
    partial.replace(path)


def run_job(
    out_path: Path, force: bool = False, *, sentences_path: Path = SENTENCES_PATH, encoder: Encoder | None = None
) -> str:
    """Embed every sentence and save to `out_path`, unless it already exists. Returns "built" or "skipped"."""
    if out_path.exists() and not force:
        print(f"{out_path.name} already exists (--force rebuilds it)")
        return "skipped"
    if not sentences_path.exists():
        raise FileNotFoundError(
            f"{sentences_path} is missing: copy it from the team Drive folder, or run `uv run poe build_sentences`"
        )
    sentences = pd.read_parquet(sentences_path, columns=["sentence_id", "text"])
    emb = build_embeddings(sentences, encoder or load_encoder(), batch_size=EMBED_BATCH)
    save_embeddings(emb, out_path)
    shown = out_path.relative_to(ROOT) if out_path.is_relative_to(ROOT) else out_path
    print(f"Saved {emb.shape[0]:,} x {emb.shape[1]} embeddings to {shown}")
    return "built"


if __name__ == "__main__":
    run_job(EMBEDDINGS_PATH, force="--force" in sys.argv)
