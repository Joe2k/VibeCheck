"""Sentence embeddings for meaning search: float16, L2-normalized, row i = sentence_id i.

uv run python -m vibecheck.features.embeddings [--force]    # embeddings.npy (Task 13)
"""

from pathlib import Path

import numpy as np
import pandas as pd

from vibecheck.schema import Encoder


def build_embeddings(sentences: pd.DataFrame, encoder: Encoder, batch_size: int = 256) -> np.ndarray:
    """Encode `sentences["text"]`. Stub until Task 13: empty."""
    return np.zeros((0, 0), dtype=np.float16)


def run_job(out_path: Path, force: bool = False) -> str:
    """Build and save embeddings unless `out_path` exists; returns what it did. Stub until Task 13."""
    return ""


if __name__ == "__main__":
    print("build_embeddings is a stub until Task 13")
