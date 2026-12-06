import pandas as pd

from vibecheck.features.vibe_tags import pick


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
