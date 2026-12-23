"""Unit tests for topic modeling (NMF and BERTopic small-dataset guardrail)."""

from __future__ import annotations

from ml.topic_modeling import run_bertopic, run_nmf_topics


def test_nmf_topics_on_sample_records(small_labeled_records):
    texts = [r["feedback_text"] for r in small_labeled_records]
    sents = [r["sentiment"] for r in small_labeled_records]
    res = run_nmf_topics(texts, sentiments=sents, n_topics=3)
    assert not res.insufficient_data
    assert len(res.assignments) == len(texts)
    assert len(res.topics) >= 1
    assert all("keywords" in t and "sentiment_distribution" in t for t in res.topics)


def test_nmf_small_dataset_handled_gracefully():
    res = run_nmf_topics(["Great app", "Bad app"])
    assert res.insufficient_data
    assert res.topics == []


def test_bertopic_small_dataset_reports_insufficient_data():
    res = run_bertopic(["One", "Two", "Three"], embeddings=None, min_records=15)
    assert res.insufficient_data
    assert "at least 15" in res.message
