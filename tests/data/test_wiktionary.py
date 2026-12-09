from vibecheck.data.wiktionary import select_senses, select_slang


def entry(word, *senses, pos="adj"):
    return {"word": word, "pos": pos, "lang_code": "en", "senses": list(senses)}


def sense(gloss, *tags):
    return {"glosses": ["parent sense", gloss], "tags": list(tags)}


def test_keeps_slang_informal_and_colloquial_senses():
    records = [
        entry("Boujee", sense("Fancy, upscale.", "US", "slang")),
        entry("comfy", sense("Comfortable.", "informal")),
        entry("lit", sense("Exciting, excellent.", "colloquial"), sense("Lighted.")),
    ]
    df = select_slang(records)
    assert df.to_dict("records") == [
        {"term": "boujee", "pos": "adj", "gloss": "Fancy, upscale."},
        {"term": "comfy", "pos": "adj", "gloss": "Comfortable."},
        {"term": "lit", "pos": "adj", "gloss": "Exciting, excellent."},
    ]


def test_spelling_variants_inherit_slang_senses_of_their_target():
    # "lowkey" is only "Alternative spelling of low-key"; the slang tag sits on "low-key".
    alias = {"glosses": ["Alternative spelling of low-key."], "tags": ["alt-of"], "alt_of": [{"word": "low-key"}]}
    plural = {"glosses": ["plural of slap"], "tags": ["form-of"], "form_of": [{"word": "slap"}]}
    records = [
        entry("lowkey", alias, pos="adv"),
        entry("slaps", plural, pos="verb"),
        entry("low-key", sense("Kind of.", "colloquial"), pos="adv"),
        entry("slap", sense("To be excellent.", "slang"), pos="verb"),
    ]
    df = select_slang(records)
    assert dict(zip(df["term"], df["gloss"], strict=True)) == {
        "low-key": "Kind of.",
        "slap": "To be excellent.",
        "lowkey": "Kind of.",
        "slaps": "To be excellent.",
    }


def test_keeps_derogatory_slang_but_not_offensive():
    records = [entry("bougie", sense("Snobbish, middle-class.", "slang", "derogatory"))]
    assert select_slang(records)["term"].tolist() == ["bougie"]


def test_drops_offensive_senses_names_and_other_languages():
    records = [
        entry("jerkface", sense("A rude person.", "slang", "offensive")),
        entry("Bob", sense("A man's name.", "slang"), pos="name"),
        {**entry("bof", sense("Meh.", "slang")), "lang_code": "fr"},
        entry("wordless"),  # no senses
    ]
    assert select_slang(records).empty


def test_select_senses_keeps_every_sense_of_a_slang_word_but_drops_dated_ones():
    records = [
        entry(
            "lit",
            sense("Exciting, captivating; fun.", "slang"),
            sense("Illuminated."),
            sense("Drunk.", "slang", "dated"),
        ),
        entry("lamp", sense("A light.")),  # no slang sense: left out
    ]
    df = select_senses(records)
    assert df.to_dict("records") == [
        {"term": "lit", "pos": "adj", "gloss": "Exciting, captivating; fun.", "slang": True},
        {"term": "lit", "pos": "adj", "gloss": "Illuminated.", "slang": False},
    ]


def test_select_senses_normalizes_terms_and_variants_inherit_only_slang_senses():
    plural = {"glosses": ["plural of vibe"], "tags": ["form-of"], "form_of": [{"word": "vibe"}]}
    records = [
        entry("vibes", plural, pos="noun"),
        entry("vibe", sense("An atmosphere.", "slang"), sense("A vibraphone."), pos="noun"),
        entry("Low-key", sense("Understated.", "slang")),
    ]
    df = select_senses(records)
    assert sorted(zip(df["term"], df["gloss"], df["slang"], strict=True)) == [
        ("low key", "Understated.", True),
        ("vibe", "A vibraphone.", False),
        ("vibe", "An atmosphere.", True),
        ("vibes", "An atmosphere.", True),
    ]


def test_select_senses_counts_only_slang_tags_as_slang():
    # Everyday words have loose "informal" senses ("tasty" = "Something tasty"); only "slang" marks real slang.
    records = [
        entry("tasty", sense("Something tasty.", "informal"), sense("Delicious.")),
        entry("cap", sense("A lie.", "slang"), sense("A cappuccino.", "informal"), pos="noun"),
    ]
    assert select_senses(records).values.tolist() == [
        ["cap", "noun", "A lie.", True],
        ["cap", "noun", "A cappuccino.", False],
    ]
