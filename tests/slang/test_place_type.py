import pytest

from vibecheck.slang.expand import detect_place_type


@pytest.mark.parametrize(
    "q,expected",
    [
        ("aesthetic cafe", "cafe"),
        ("good coffee", "cafe"),
        ("Steak House date", "restaurant"),
        ("cocktail bar", "bar"),
        ("dinner spot", None),
        ("barber", None),
        ("", None),
    ],
)
def test_detect_place_type(q, expected):
    assert detect_place_type(q) == expected


@pytest.mark.parametrize(
    "q,expected",
    [
        ("best bars in the mission", "bar"),
        ("cute cafes", "cafe"),
        ("Bakeries near me", "cafe"),
        ("cheap RESTAURANTS", "restaurant"),
        ("café with wifi", "cafe"),
        ("chill pubs", "bar"),
        ("barbershop", None),
        ("barbecue spot", None),
        ("!!!", None),
    ],
)
def test_plurals_case_and_near_misses(q, expected):
    assert detect_place_type(q) == expected


def test_first_match_wins_in_cafe_restaurant_bar_order():
    assert detect_place_type("coffee then cocktails at a bar") == "cafe"
    assert detect_place_type("restaurant with a bar") == "restaurant"
