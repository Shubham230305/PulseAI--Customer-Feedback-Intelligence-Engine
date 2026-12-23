"""Unit tests for classical ML sentiment models and transformer class validation."""

from __future__ import annotations

import pytest

from ml.sentiment import ClassicalSentimentEngine, _canonicalize_model_labels


def test_classical_models_train_and_predict(small_labeled_records):
    texts = [r["feedback_text"] for r in small_labeled_records]
    labels = [r["sentiment"] for r in small_labeled_records]

    for key in ("logistic_regression", "multinomial_nb", "linear_svm"):
        engine = ClassicalSentimentEngine(model_key=key, random_state=42)
        engine.fit(texts, labels)
        preds = engine.predict(["Checkout crashed and charged twice", "Fast delivery, love it"])
        assert len(preds) == 2
        assert all(p.label in {"Positive", "Neutral", "Negative"} for p in preds)
        assert all(0.0 <= p.confidence <= 1.0 for p in preds)


def test_transformer_rejects_binary_label_map():
    with pytest.raises(ValueError, match="does not genuinely support all 3 required classes"):
        _canonicalize_model_labels({0: "NEGATIVE", 1: "POSITIVE"})


def test_transformer_accepts_genuine_3class_maps():
    mapped_named = _canonicalize_model_labels({0: "negative", 1: "neutral", 2: "positive"})
    assert mapped_named == {0: "Negative", 1: "Neutral", 2: "Positive"}

    mapped_generic = _canonicalize_model_labels({0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"})
    assert mapped_generic == {0: "Negative", 1: "Neutral", 2: "Positive"}
