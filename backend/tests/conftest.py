"""Shared lightweight test fixtures for PulseAI (no large model downloads)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.sentiment import SentimentPrediction


@pytest.fixture
def sample_df() -> pd.DataFrame:
    path = ROOT_DIR / "data" / "sample_feedback.csv"
    return pd.read_csv(path)


@pytest.fixture
def small_labeled_records() -> list[dict]:
    return [
        {
            "feedback_id": "T-1",
            "feedback_text": "Checkout payment fails with error 402 and charged me twice!",
            "date": "2026-12-18",
            "product": "PulsePay",
            "category": "Technical",
            "rating": 1,
            "sentiment": "Negative",
        },
        {
            "feedback_id": "T-2",
            "feedback_text": "Payment gateway timed out during checkout and froze the page.",
            "date": "2026-12-19",
            "product": "PulsePay",
            "category": "Technical",
            "rating": 1,
            "sentiment": "Negative",
        },
        {
            "feedback_id": "T-3",
            "feedback_text": "Card checkout crashes repeatedly after the new update.",
            "date": "2026-12-20",
            "product": "PulsePay",
            "category": "Technical",
            "rating": 1,
            "sentiment": "Negative",
        },
        {
            "feedback_id": "T-4",
            "feedback_text": "Fast next-day delivery and packaging kept everything intact!",
            "date": "2026-11-10",
            "product": "PulseHome",
            "category": "Delivery",
            "rating": 5,
            "sentiment": "Positive",
        },
        {
            "feedback_id": "T-5",
            "feedback_text": "Love the clean interface and snappy onboarding experience.",
            "date": "2026-11-15",
            "product": "PulseCloud",
            "category": "Product Quality",
            "rating": 5,
            "sentiment": "Positive",
        },
        {
            "feedback_id": "T-6",
            "feedback_text": "Customer support resolved my migration ticket quickly and kindly.",
            "date": "2026-11-22",
            "product": "PulseDesk",
            "category": "Customer Support",
            "rating": 5,
            "sentiment": "Positive",
        },
        {
            "feedback_id": "T-7",
            "feedback_text": "Pricing is fair and standard features cover our basic workflow.",
            "date": "2026-11-25",
            "product": "PulseCloud",
            "category": "Pricing",
            "rating": 3,
            "sentiment": "Neutral",
        },
        {
            "feedback_id": "T-8",
            "feedback_text": "It works fine for simple tasks, nothing amazing or terrible.",
            "date": "2026-12-01",
            "product": "PulseHome",
            "category": "Product Quality",
            "rating": 3,
            "sentiment": "Neutral",
        },
        {
            "feedback_id": "T-9",
            "feedback_text": "My parcel arrived five days late and the box was crushed.",
            "date": "2026-11-05",
            "product": "PulseHome",
            "category": "Delivery",
            "rating": 1,
            "sentiment": "Negative",
        },
        {
            "feedback_id": "T-10",
            "feedback_text": "Delivery was delayed again without courier tracking updates.",
            "date": "2026-11-28",
            "product": "PulseHome",
            "category": "Delivery",
            "rating": 2,
            "sentiment": "Negative",
        },
    ]


class FakeEmbedder:
    """Deterministic lightweight embedder for fast offline tests."""

    model_name = "fake-unit-test-embedder"
    is_loaded = True

    def encode(self, texts, normalize=True):
        vecs = []
        for t in texts:
            tl = str(t).lower()
            v = np.array(
                [
                    1.0 if any(w in tl for w in ("payment", "checkout", "card", "charged", "gateway")) else 0.05,
                    1.0 if any(w in tl for w in ("delivery", "parcel", "courier", "shipping", "late", "box")) else 0.05,
                    1.0 if any(w in tl for w in ("love", "fast", "clean", "resolved", "great", "kindly")) else 0.05,
                    1.0 if any(w in tl for w in ("pricing", "fair", "fine", "workflow", "basic", "average")) else 0.05,
                    0.2 + (len(tl) % 7) * 0.03,
                ],
                dtype=np.float32,
            )
            if normalize:
                norm = np.linalg.norm(v)
                v = v / (norm if norm > 0 else 1.0)
            vecs.append(v)
        return np.stack(vecs, axis=0)


class FakeTransformerSentiment:
    """Deterministic 3-class sentiment stub for offline API & integration tests."""

    model_name = "fake-3class-transformer"
    is_loaded = True

    def predict(self, texts):
        out = []
        for t in texts:
            tl = str(t).lower()
            if any(w in tl for w in ("fail", "crash", "charged", "late", "delay", "crushed", "froze", "timeout", "outage")):
                label, scores = "Negative", {"Negative": 0.90, "Neutral": 0.07, "Positive": 0.03}
            elif any(w in tl for w in ("love", "fast", "clean", "great", "intact", "resolved", "kindly")):
                label, scores = "Positive", {"Negative": 0.03, "Neutral": 0.08, "Positive": 0.89}
            else:
                label, scores = "Neutral", {"Negative": 0.12, "Neutral": 0.76, "Positive": 0.12}
            out.append(
                SentimentPrediction(
                    label=label,
                    confidence=scores[label],
                    scores=scores,
                    model_name=self.model_name,
                    model_type="transformer",
                )
            )
        return out
