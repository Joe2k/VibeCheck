import pandas as pd

from vibecheck.data.sentences import build_sentences, lemmatize, load_nlp


def test_lemmatize_keeps_lowercase_content_lemmas():
    assert lemmatize(["The flies were everywhere!", "Super COZY couches", ""]) == ["fly", "super cozy couch", ""]


def test_sentence_ids_are_deterministic_and_sorted():
    reviews = pd.DataFrame(
        {"gmap_id": ["b", "a", "a"], "time": [3, 1, 1], "text": ["Loud bar. Fun.", "Cozy. Warm!", "Quiet."]}
    )
    df = build_sentences(reviews, load_nlp())
    assert df["sentence_id"].tolist() == list(range(len(df)))
    assert df["gmap_id"].tolist()[:3] == ["a", "a", "a"]  # gmap_id first
    assert df["text"].tolist()[:2] == ["Cozy.", "Warm!"]  # same time: review row order, then position


def test_newest_review_comes_first():
    reviews = pd.DataFrame({"gmap_id": ["a", "a"], "time": [1, 2], "text": ["Old one.", "New one."]})
    assert build_sentences(reviews, load_nlp())["text"].tolist() == ["New one.", "Old one."]


def test_lemmas_are_lowercase_content_words():
    reviews = pd.DataFrame({"gmap_id": ["a"], "time": [1], "text": ["The flies were everywhere!"]})
    assert build_sentences(reviews, load_nlp()).loc[0, "lemmas"] == "fly"


def test_empty_fragments_are_dropped():
    df = build_sentences(pd.DataFrame({"gmap_id": ["a"], "time": [1], "text": ["Great. . ..."]}), load_nlp())
    assert len(df) == 1 and df.loc[0, "text"].startswith("Great")  # spaCy keeps "Great. ."; "..." is dropped


def test_line_breaks_end_sentences():
    text = "Worth the wait.\n\nLil bloodies - delicious\nGreat staff"
    df = build_sentences(pd.DataFrame({"gmap_id": ["a"], "time": [1], "text": [text]}), load_nlp())
    assert df["text"].tolist() == ["Worth the wait.", "Lil bloodies - delicious", "Great staff"]
