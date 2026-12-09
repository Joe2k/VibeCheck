import dataclasses
import inspect

import pytest

from vibecheck.schema import Expansion, GraderCard, PlaceCard, Result, SlangHit, SystemConfig


def params(fn) -> list[str]:
    return list(inspect.signature(fn).parameters)


def test_every_contract_exists_with_its_signature():
    from vibecheck.evaluation import judge, metrics
    from vibecheck.search import hybrid, keyword
    from vibecheck.slang import expand, rewrite

    assert list(inspect.signature(keyword.keyword_search).parameters) == ["index", "text", "k", "mask"]
    assert list(inspect.signature(hybrid.search).parameters) == ["index", "query", "system", "k"]
    assert list(inspect.signature(expand.expand).parameters) == ["lexicon", "encoder", "query", "common", "contexts"]
    assert list(inspect.signature(judge.judge).parameters)[:3] == ["index", "pairs", "test_set"]
    assert params(rewrite.rewrite) == ["query", "complete_fn"]
    assert params(metrics.score) == ["runs", "grades", "mrr_k", "query_ids", "systems"]


def test_the_other_track_signatures():
    from vibecheck import llm
    from vibecheck.data import sentences
    from vibecheck.evaluation import metrics, test_set
    from vibecheck.features import embeddings, sentiment, vibe_tags
    from vibecheck.search import hybrid, index, semantic
    from vibecheck.slang import dictionaries, expand

    assert params(sentences.build_sentences) == ["reviews", "nlp"]
    assert params(semantic.semantic_search) == ["index", "text", "k", "mask"]
    assert params(hybrid.rrf_merge) == ["lists", "c"]
    assert params(hybrid.place_scores) == ["index", "scores", "n"]
    assert params(index.place_card) == ["index", "result"]
    assert params(expand.spot_slang) == ["lexicon", "query", "common"]
    assert params(dictionaries.build_slang_senses) == ["wiki", "ud", "common", "per_term", "everyday"]
    assert params(llm.complete) == ["model", "prompt", "transport", "cache_dir"]
    assert params(test_set.build_test_set) == ["hand", "drafts", "tags", "seed"]
    assert params(metrics.paired_bootstrap) == ["scores", "a", "b", "metric", "n", "seed"]
    assert params(embeddings.build_embeddings) == ["sentences", "encoder", "batch_size"]
    assert params(sentiment.build_sentiment) == ["sentences", "classify", "batch_size"]
    assert params(vibe_tags.build_vibe_tags) == ["reviews", "extract"]


def test_schema_types_are_frozen():
    hit = SlangHit("boujee", "fancy", "wiktionary")
    with pytest.raises(dataclasses.FrozenInstanceError):
        hit.term = "x"
    for cls in (SlangHit, Expansion, Result, PlaceCard, GraderCard, SystemConfig):
        assert cls.__dataclass_params__.frozen


def test_systems_add_one_thing_each():
    from vibecheck.search.systems import SYSTEMS

    assert list(SYSTEMS) == ["S1", "S2", "S3", "S4", "S5", "S6"]
    assert SYSTEMS["S1"] == SystemConfig("original", ("bm25",))
    assert SYSTEMS["S2"].retrievers == ("dense",)
    assert [SYSTEMS[s].query for s in ("S3", "S4", "S5")] == ["original", "expanded", "rewritten"]
    assert SYSTEMS["S6"] == SystemConfig("expanded", ("bm25", "dense"), rerank=True)
    assert not any(SYSTEMS[s].rerank for s in ("S1", "S2", "S3", "S4", "S5"))


def test_config_names_every_model():
    from vibecheck.config import MODELS

    assert set(MODELS) == {"grader", "rewriter", "drafter", "encoder", "sentiment", "reranker"}
