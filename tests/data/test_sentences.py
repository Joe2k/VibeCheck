import pandas as pd
import spacy

from vibecheck.config import SPACY_MODEL
from vibecheck.data.sentences import build_sentences, lemmatize


def test_lemmatize_keeps_lowercase_content_lemmas():
    assert lemmatize(["The flies were everywhere!", "Super COZY couches", ""]) == ["fly", "super cozy couch", ""]


def test_sentence_ids_are_deterministic_and_sorted(nlp):
    reviews = pd.DataFrame(
        {"gmap_id": ["b", "a", "a"], "time": [3, 1, 1], "text": ["Loud bar. Fun.", "Cozy. Warm!", "Quiet."]}
    )
    df = build_sentences(reviews, nlp)
    assert df["sentence_id"].tolist() == list(range(len(df)))
    assert df["gmap_id"].tolist()[:3] == ["a", "a", "a"]  # gmap_id first
    assert df["text"].tolist()[:2] == ["Cozy.", "Warm!"]  # same time: review row order, then position


def test_newest_review_comes_first(nlp):
    reviews = pd.DataFrame({"gmap_id": ["a", "a"], "time": [1, 2], "text": ["Old one.", "New one."]})
    assert build_sentences(reviews, nlp)["text"].tolist() == ["New one.", "Old one."]


def test_lemmas_are_lowercase_content_words(nlp):
    reviews = pd.DataFrame({"gmap_id": ["a"], "time": [1], "text": ["The flies were everywhere!"]})
    assert build_sentences(reviews, nlp).loc[0, "lemmas"] == "fly"


def test_empty_fragments_are_dropped(nlp):
    df = build_sentences(pd.DataFrame({"gmap_id": ["a"], "time": [1], "text": ["Great. . ..."]}), nlp)
    assert len(df) == 1 and df.loc[0, "text"].startswith("Great")  # spaCy keeps "Great. ."; "..." is dropped


def test_line_breaks_end_sentences(nlp):
    text = "Worth the wait.\n\nLil bloodies - delicious\nGreat staff"
    df = build_sentences(pd.DataFrame({"gmap_id": ["a"], "time": [1], "text": [text]}), nlp)
    assert df["text"].tolist() == ["Worth the wait.", "Lil bloodies - delicious", "Great staff"]


def test_missing_review_text_gives_no_sentences(nlp):
    reviews = pd.DataFrame({"gmap_id": ["a", "a"], "time": [2, 1], "text": [None, "Still here."]})
    assert build_sentences(reviews, nlp)["text"].tolist() == ["Still here."]


def test_works_with_a_plain_spacy_model():
    plain = spacy.load(SPACY_MODEL, exclude=["parser", "ner"])  # senter ships disabled
    reviews = pd.DataFrame({"gmap_id": ["a"], "time": [1], "text": ["Cozy spot. Great coffee."]})
    assert build_sentences(reviews, plain)["text"].tolist() == ["Cozy spot.", "Great coffee."]
