import pandas as pd

from vibecheck.analysis.place_stats import tag_counts


def test_tag_counts_most_common_first():
    places = pd.DataFrame({"misc": [{"Atmosphere": ["Cozy", "Casual"]}, {"Atmosphere": ["Cozy"]}, {}]})
    assert tag_counts(places, "Atmosphere").values.tolist() == [["Cozy", 2], ["Casual", 1]]
