"""LLM grader: how well each place fits each search, 0-3."""

import re
from collections.abc import Callable

import numpy as np
import pandas as pd

from vibecheck import llm
from vibecheck.config import GRADER_PROMPT, GRADER_RETRY, JUDGE_BATCH, MODELS
from vibecheck.schema import GraderCard
from vibecheck.search.index import SearchIndex

GRADE_LINE = re.compile(r"^\s*(\d+)\s*[:.)\-]\s*([0-3])\s*$")


def _unit(vecs: np.ndarray) -> np.ndarray:
    """Rows scaled to length 1."""
    vecs = np.asarray(vecs, dtype=np.float32)
    return vecs / np.maximum(np.linalg.norm(vecs, axis=-1, keepdims=True), 1e-9)


def grader_card(index: SearchIndex, gmap_id: str, gloss: str) -> GraderCard:
    """The place's 3 sentences closest to the gloss (negative ones too), with no vibe tags."""
    place = index.places.loc[gmap_id]
    rows = index.sentences.index[index.sentences["gmap_id"] == gmap_id].to_numpy()
    sims = _unit(index.embeddings[rows]) @ _unit(index.encoder.encode([gloss]))[0]
    best = rows[np.argsort(-sims, kind="stable")[:3]]
    category = place["category"]
    category = ", ".join(category) if not isinstance(category, str) else category
    price = place["price"] if isinstance(place["price"], str) else None
    return GraderCard(gmap_id, place["name"], category, price, tuple(index.sentences["text"].iloc[best]))


def _card_text(n: int, card: GraderCard) -> str:
    """One numbered card for the prompt."""
    head = f"{n}. {card.name} ({card.category}{', ' + card.price if card.price else ''})"
    return "\n".join([head, *(f"   - {s}" for s in card.sentences)])


def parse_grades(reply: str, n: int) -> dict[int, int]:
    """{card number: grade} from lines like "2: 3"; numbers outside 1..n are ignored."""
    found = {}
    for line in reply.splitlines():
        m = GRADE_LINE.match(line)
        if m and 1 <= int(m.group(1)) <= n:
            found.setdefault(int(m.group(1)), int(m.group(2)))
    return found


def _ask(prompt: str, complete_fn: Callable[[str, str], str], n: int) -> dict[int, int]:
    """Grades from one call; an LLM error counts as an empty reply."""
    try:
        return parse_grades(complete_fn(MODELS["grader"], prompt), n)
    except llm.LLMError:
        return {}


def grade_batch(query: pd.Series, cards: list[GraderCard], complete_fn: Callable[[str, str], str]) -> list[float]:
    """Grades for up to JUDGE_BATCH cards of one search; retried once with digits only, then NaN."""
    body = "\n\n".join(_card_text(i, c) for i, c in enumerate(cards, 1))
    prompt = GRADER_PROMPT.format(text=query["text"], gloss=query["gloss"], cards=body)
    grades = _ask(prompt, complete_fn, len(cards))
    if len(grades) < len(cards):
        grades = {**_ask(f"{prompt}\n{GRADER_RETRY}", complete_fn, len(cards)), **grades}
    return [float(grades.get(i, np.nan)) for i in range(1, len(cards) + 1)]


def judge(
    index: SearchIndex,
    pairs: pd.DataFrame,
    test_set: pd.DataFrame,
    complete_fn: Callable[[str, str], str] = llm.complete,
) -> pd.DataFrame:
    """Grade every (query_id, gmap_id) pair: columns query_id, gmap_id, grade, model."""
    queries = test_set.set_index("query_id")
    rows = []
    for query_id, group in pairs.drop_duplicates(["query_id", "gmap_id"]).groupby("query_id", sort=False):
        query = queries.loc[query_id]
        ids = group["gmap_id"].tolist()
        for start in range(0, len(ids), JUDGE_BATCH):
            batch = ids[start : start + JUDGE_BATCH]
            cards = [grader_card(index, g, query["gloss"]) for g in batch]
            grades = grade_batch(query, cards, complete_fn)
            rows += [(query_id, g, grade, MODELS["grader"]) for g, grade in zip(batch, grades, strict=True)]
    out = pd.DataFrame(rows, columns=["query_id", "gmap_id", "grade", "model"])
    return out.astype({"grade": "float"})
