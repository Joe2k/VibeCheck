"""The 100 test searches: tag queries + hand-written + LLM drafts, split 25 practice / 75 test."""

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from vibecheck import llm
from vibecheck.config import (
    DRAFT_PROMPT,
    DRAFTS_PATH,
    DRAFTS_RAW_PATH,
    HAND_QUERIES_PATH,
    MODELS,
    SPLIT_SEED,
    TEST_SET_PATH,
)
from vibecheck.evaluation.tag_queries import tag_test_queries

DRAFT_KINDS = {"slang", "plain", "mixed"}

TEST_SET_COLUMNS = ["query_id", "text", "gloss", "kind", "split", "source"]


def build_test_set(
    hand: pd.DataFrame, drafts: pd.DataFrame, tags: pd.DataFrame, seed: int = SPLIT_SEED
) -> pd.DataFrame:
    """Give ids q001.. in order tags, hand, drafts, then split 25 practice / 75 test."""
    parts = [
        df[["text", "gloss", "kind"]].assign(source=src) for df, src in ((tags, "tag"), (hand, "hand"), (drafts, "llm"))
    ]
    ts = pd.concat(parts, ignore_index=True)
    if len(ts) != 100:
        raise ValueError(f"need exactly 100 queries, got {len(ts)}")
    for col in ("text", "gloss"):
        if (ts[col].fillna("").astype(str).str.strip() == "").any():
            raise ValueError(f"every query needs a {col}")
    if not set(ts["kind"]) <= DRAFT_KINDS:
        raise ValueError(f"kind must be one of {sorted(DRAFT_KINDS)}")
    if ts["text"].str.strip().str.lower().duplicated().any():
        raise ValueError("a search text repeats")
    ts.insert(0, "query_id", [f"q{i:03d}" for i in range(1, 101)])
    practice = set(np.random.default_rng(seed).permutation(100)[:25])
    ts["split"] = ["practice" if i in practice else "test" for i in range(100)]
    return ts[TEST_SET_COLUMNS]


def build_frozen(
    hand_path: Path = HAND_QUERIES_PATH, drafts_path: Path = DRAFTS_PATH, out: Path = TEST_SET_PATH, force: bool = False
) -> int:
    """Build the test set from the two JSON-lines files and write it once. Returns the exit code."""
    for path in (hand_path, drafts_path):
        if not path.exists():
            raise FileNotFoundError(f"missing input file: {path}")
    if out.exists() and not force:
        print(f"{out} is frozen; pass --force to overwrite")
        return 1
    ts = build_test_set(
        pd.read_json(hand_path, lines=True, dtype=False, convert_dates=False),
        pd.read_json(drafts_path, lines=True, dtype=False, convert_dates=False),
        tag_test_queries(),
    )
    part = out.with_name(out.name + ".part")
    ts.to_parquet(part, index=False)
    part.replace(out)
    print(f"{len(ts)} queries {ts['split'].value_counts().to_dict()} -> {out}")
    return 0


def parse_drafts(reply: str) -> list[dict]:
    """Valid {"text", "gloss", "kind"} JSON lines from a reply; anything else is skipped."""
    rows = []
    for line in reply.splitlines():
        try:
            row = json.loads(line.strip().rstrip(","))
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict) or row.get("kind") not in DRAFT_KINDS:
            continue
        text, gloss = str(row.get("text", "")).strip(), str(row.get("gloss", "")).strip()
        if text and gloss:
            rows.append({"text": text, "gloss": gloss, "kind": row["kind"]})
    return rows


def draft_queries(
    n_batches: int = 10, per_batch: int = 10, complete_fn: Callable[[str, str], str] = llm.complete
) -> pd.DataFrame:
    """Ask the drafter LLM for test searches (text, gloss, kind, source="llm"), one call per batch."""
    rows = []
    for i in range(1, n_batches + 1):
        prompt = DRAFT_PROMPT.format(per_batch=per_batch, i=i, n_batches=n_batches)
        try:
            rows += parse_drafts(complete_fn(MODELS["drafter"], prompt))
        except llm.LLMError as err:
            print(f"batch {i}: {err}")
    drafts = pd.DataFrame(rows, columns=["text", "gloss", "kind"]).assign(source="llm")
    return drafts[~drafts["text"].str.lower().duplicated()].reset_index(drop=True)


def save_drafts(drafts: pd.DataFrame, path: Path = DRAFTS_RAW_PATH) -> None:
    """Write drafts as JSON lines for the Task 27 review."""
    path.parent.mkdir(parents=True, exist_ok=True)
    drafts.to_json(path, orient="records", lines=True, force_ascii=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true", help="build the frozen test set instead of drafting")
    parser.add_argument("--force", action="store_true", help="with --build: overwrite an existing test set")
    args = parser.parse_args()
    if args.build:
        raise SystemExit(build_frozen(force=args.force))
    drafts = draft_queries()
    save_drafts(drafts)
    print(f"{len(drafts)} drafts {drafts['kind'].value_counts().to_dict()} -> {DRAFTS_RAW_PATH}")
