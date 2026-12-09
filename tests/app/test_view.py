from vibecheck.app.view import demo_view


def test_view_compares_vibecheck_with_keyword(index):
    v = demo_view(index, "boujee dinner spot")
    assert v.slang[0].term == "boujee" and v.vibecheck[0].name == "Gilded Steakhouse"
    assert v.keyword and v.note is None


def test_view_explains_unsupported_filters(index):
    assert "neighbourhood" in demo_view(index, "cheap bar in the Mission").note
    assert "neighbourhood" in demo_view(index, "expensive dinner").note


def test_view_of_a_query_with_no_words_is_empty(index):
    v = demo_view(index, "  ?! ")
    assert v.vibecheck == () and v.keyword == () and v.slang == ()
