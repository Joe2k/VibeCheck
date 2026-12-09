"""What the demo shows for one search: VibeCheck (S4) next to keyword search (S1)."""

import re
from dataclasses import dataclass

from vibecheck.schema import PlaceCard, SlangHit
from vibecheck.search.hybrid import search
from vibecheck.search.index import SearchIndex, place_card

UNSUPPORTED = re.compile(r"\b(cheap|expensive|in the)\b", re.IGNORECASE)
NOTE = "Price and neighbourhood aren't supported"


@dataclass(frozen=True)
class DemoView:
    """Slang found in the query, S4's places, S1's places, and a note when the query asks for what we can't do."""

    slang: tuple[SlangHit, ...]
    vibecheck: tuple[PlaceCard, ...]
    keyword: tuple[PlaceCard, ...]
    note: str | None


def demo_view(index: SearchIndex, query: str) -> DemoView:
    """VibeCheck (S4) and keyword (S1) results for `query`, with the slang S4 found."""
    ours, keyword = search(index, query, "S4"), search(index, query, "S1")
    return DemoView(
        slang=ours[0].slang if ours else (),
        vibecheck=tuple(place_card(index, r) for r in ours),
        keyword=tuple(place_card(index, r) for r in keyword),
        note=NOTE if UNSUPPORTED.search(query) else None,
    )
