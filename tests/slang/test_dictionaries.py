import pandas as pd

from vibecheck.slang.dictionaries import best_definitions


def test_best_definitions_picks_top_voted_and_marks_missing():
    defs = pd.DataFrame(
        {
            "word": ["Lowkey", "lowkey"],
            "up_votes": [300, 900],
            "definition": ["quietly", "to keep;;things secret"],
        }
    )
    best = best_definitions(defs, ["lowkey", "boujee"])
    assert best["lowkey"] == "to keep things secret"
    assert pd.isna(best["boujee"])
