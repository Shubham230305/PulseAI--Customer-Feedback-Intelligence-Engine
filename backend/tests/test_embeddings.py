"""Unit tests for semantic embeddings, cosine similarity, and near-duplicate detection."""

from __future__ import annotations

import numpy as np

from ml.embeddings import cosine_similarity_matrix, find_near_duplicates, search_similar


def test_cosine_similarity_and_search(small_labeled_records):
    from tests.conftest import FakeEmbedder

    emb = FakeEmbedder()
    corpus = emb.encode([r["feedback_text"] for r in small_labeled_records])
    query = emb.encode(["checkout payment failed with duplicate card charge"])[0]
    results = search_similar(query, corpus, small_labeled_records, top_k=3)
    assert len(results) == 3
    assert results[0]["similarity_score"] >= results[1]["similarity_score"]
    assert "payment" in results[0]["feedback_text"].lower() or "checkout" in results[0]["feedback_text"].lower()


def test_find_near_duplicates():
    vecs = np.array(
        [
            [1.0, 0.0],
            [0.99, 0.05],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )
    recs = [
        {"feedback_id": "A", "feedback_text": "Checkout crashed twice"},
        {"feedback_id": "B", "feedback_text": "Checkout crashed twice!"},
        {"feedback_id": "C", "feedback_text": "Delivery arrived early"},
    ]
    sim = cosine_similarity_matrix(vecs)
    assert sim.shape == (3, 3)
    pairs = find_near_duplicates(vecs, recs, threshold=0.95)
    assert len(pairs) == 1
    assert pairs[0]["source_id"] == "A"
    assert pairs[0]["target_id"] == "B"
