"""The 100 test searches: tag queries + hand-written + LLM drafts, split 25 practice / 75 test."""

import json
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from vibecheck import llm
from vibecheck.config import DRAFT_PROMPT, DRAFTS_RAW_PATH, MODELS, SPLIT_SEED

DRAFT_KINDS = {"slang", "plain", "mixed"}

TEST_SET_COLUMNS = ["query_id", "text", "gloss", "kind", "split", "source"]


def build_test_set(
    hand: pd.DataFrame, drafts: pd.DataFrame, tags: pd.DataFrame, seed: int = SPLIT_SEED
) -> pd.DataFrame:
    """Give ids q001.. in order tags, hand, drafts, then split practice/test. Stub until Task 7."""
    return pd.DataFrame(columns=TEST_SET_COLUMNS)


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
    drafts = draft_queries()
    save_drafts(drafts)
    print(f"{len(drafts)} drafts {drafts['kind'].value_counts().to_dict()} -> {DRAFTS_RAW_PATH}")
