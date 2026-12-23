"""Unit tests for semantic clustering and aspect-based sentiment analysis."""

from __future__ import annotations

from ml.aspect_analysis import analyze_aspect_sentiment
from ml.clustering import run_clustering


def test_kmeans_clustering_and_silhouette(small_labeled_records):
    from tests.conftest import FakeEmbedder

    texts = [r["feedback_text"] for r in small_labeled_records]
    sents = [r["sentiment"] for r in small_labeled_records]
    embs = FakeEmbedder().encode(texts)

    res = run_clustering(texts, embs, sentiments=sents, method="kmeans", n_clusters=3, projection_method="pca")
    assert not res.insufficient_data
    assert len(res.labels) == len(texts)
    assert len(res.coordinates_2d) == len(texts)
    assert res.silhouette_score is not None
    assert -1.0 <= res.silhouette_score <= 1.0
    assert all("representative_feedback" in c and "dominant_sentiment" in c for c in res.clusters)


def test_hdbscan_clustering_runs_without_native_errors(small_labeled_records):
    from tests.conftest import FakeEmbedder

    texts = [r["feedback_text"] for r in small_labeled_records]
    embs = FakeEmbedder().encode(texts)
    res = run_clustering(texts, embs, method="hdbscan", min_cluster_size=2, projection_method="pca")
    assert not res.insufficient_data
    assert len(res.labels) == len(texts)


def test_aspect_analysis_handles_mixed_clauses():
    records = [
        {
            "feedback_id": "A1",
            "feedback_text": "Delivery was fast and intact, but pricing is too expensive and support was terrible.",
        },
        {
            "feedback_id": "A2",
            "feedback_text": "App crashes on launch and onboarding UI is cluttered.",
        },
    ]
    res = analyze_aspect_sentiment(records)
    by_name = {a["aspect"]: a for a in res["aspects"]}
    assert by_name["Delivery"]["sentiment_distribution"]["Positive"] == 1
    assert by_name["Pricing"]["sentiment_distribution"]["Negative"] == 1
    assert by_name["Customer Support"]["sentiment_distribution"]["Negative"] == 1
    assert by_name["Application Performance"]["sentiment_distribution"]["Negative"] == 1
    assert by_name["User Experience"]["sentiment_distribution"]["Negative"] == 1
