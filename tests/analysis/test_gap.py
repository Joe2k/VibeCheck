import pandas as pd

from vibecheck.analysis.gap import gap_table, term_pattern


def test_term_pattern_whole_words():
    pattern = term_pattern(["sus", "poppin'", "low-key"])
    assert pattern.search("Kinda SUS tbh")
    assert pattern.search("place was poppin' last night")
    assert pattern.search("a low-key spot")
    assert not pattern.search("great sushi")


def test_gap_table_counts_reviews_and_places():
    reviews = pd.DataFrame(
        {
            "gmap_id": ["a", "a", "b"],
            "text": ["so boujee", "fancy and classy", "Fancy decor"],
        }
    )
    row = gap_table(reviews, {"boujee": (["boujee"], ["fancy", "classy"])}).iloc[0]
    assert (row["reviews (slang)"], row["reviews (plain)"]) == (1, 2)
    assert (row["places (slang)"], row["places (plain)"]) == (1, 2)
