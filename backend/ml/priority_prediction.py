"""Intelligent feedback priority prediction engine for PulseAI.

Supports two complementary modes:
1. Transparent Rule-Based Baseline (default & fallback when labeled priority
   training data is absent). Scores each record using weighted factors:
   - Predicted sentiment
   - Customer rating
   - Urgency / severity keywords
   - Recurring complaint frequency (topic/category count)
   - Semantic similarity cluster density / recurring issue proximity
   - Emerging frequency growth indicator
   Every prediction returns human-readable factor explanations.

2. Supervised ML Priority Classifier (TF-IDF + structured features + Logistic
   Regression) when genuine labeled priority data is supplied. If training
   labels come from synthetic demonstration data, the output explicitly flags
   `uses_synthetic_labels=True` so metrics are never misrepresented as real-world
   predictive accuracy.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from ml.preprocessing import preprocess_for_classical_ml

PRIORITY_LEVELS: tuple[str, ...] = ("Critical", "High", "Medium", "Low")

CRITICAL_KEYWORDS: tuple[str, ...] = (
    "outage", "crash", "crashes", "crashed", "charged twice", "duplicate charge",
    "data loss", "lost access", "security", "breach", "locked out",
    "locked me out", "error 402", "error 500", "500 server error", "downtime",
    "urgent", "unusable", "payment fails", "payment failed", "deducted money",
    "double charge", "freezes on the checkout", "gateway error",
)

HIGH_KEYWORDS: tuple[str, ...] = (
    "refund", "cancelled", "billed again", "billing", "bug", "broken", "broke",
    "damaged", "lost in transit", "missing", "late", "delay", "delayed",
    "timeout", "timed out", "unresponsive", "unresolved", "escalation",
    "memory leak", "battery drain", "fails", "failing", "never arrived",
    "wrong apartment", "overcharged", "35%", "hidden seat fees",
)

MEDIUM_KEYWORDS: tuple[str, ...] = (
    "slow", "cluttered", "outdated", "confusing", "steep", "pricey",
    "wish", "improvement", "average", "reset", "contrast", "scratches",
    "flimsy", "notifications", "dark mode",
)


def _match_keywords(text_lower: str, keywords: tuple[str, ...]) -> list[str]:
    hits = []
    for kw in keywords:
        if " " in kw or "%" in kw:
            if kw in text_lower:
                hits.append(kw)
        elif re.search(rf"\b{re.escape(kw)}\b", text_lower):
            hits.append(kw)
    return hits


def score_rule_based_priority(
    text: str,
    sentiment: str | None = None,
    rating: float | int | None = None,
    topic_frequency: int = 1,
    total_records: int = 1,
    similar_issue_count: int = 0,
    is_in_emerging_topic: bool = False,
) -> dict[str, Any]:
    """Compute a transparent priority score [0..100], category, and factor breakdown."""
    text_lower = (text or "").lower()
    score = 0.0
    factors: list[dict[str, Any]] = []

    # 1. Sentiment contribution (max 30)
    sent = (sentiment or "Neutral").title()
    if sent == "Negative":
        score += 28
        factors.append({"factor": "Negative sentiment", "points": 28, "detail": "Customer tone is negative"})
    elif sent == "Neutral":
        score += 10
        factors.append({"factor": "Neutral sentiment", "points": 10, "detail": "Neutral or mixed feedback"})
    else:
        score += 0
        factors.append({"factor": "Positive sentiment", "points": 0, "detail": "Positive feedback lowers urgency"})

    # 2. Rating contribution (max 20)
    if rating is not None and not (isinstance(rating, float) and np.isnan(rating)):
        try:
            r = float(rating)
            if r <= 1.0:
                score += 20
                factors.append({"factor": "Very low rating (1/5)", "points": 20, "detail": f"Rating is {r:.0f}/5"})
            elif r <= 2.0:
                score += 14
                factors.append({"factor": "Low rating (2/5)", "points": 14, "detail": f"Rating is {r:.0f}/5"})
            elif r <= 3.0:
                score += 6
                factors.append({"factor": "Mid rating (3/5)", "points": 6, "detail": f"Rating is {r:.0f}/5"})
        except (TypeError, ValueError):
            pass

    # 3. Severity keyword signals (max 35)
    crit_hits = _match_keywords(text_lower, CRITICAL_KEYWORDS)
    high_hits = _match_keywords(text_lower, HIGH_KEYWORDS)
    med_hits = _match_keywords(text_lower, MEDIUM_KEYWORDS)
    if crit_hits:
        pts = min(35, 25 + 3 * len(crit_hits))
        score += pts
        factors.append(
            {
                "factor": "Critical issue keywords",
                "points": pts,
                "detail": f"Matched: {', '.join(crit_hits[:4])}",
            }
        )
    elif high_hits:
        pts = min(24, 14 + 3 * len(high_hits))
        score += pts
        factors.append(
            {
                "factor": "High-severity keywords",
                "points": pts,
                "detail": f"Matched: {', '.join(high_hits[:4])}",
            }
        )
    elif med_hits:
        score += 8
        factors.append(
            {
                "factor": "Moderate-issue keywords",
                "points": 8,
                "detail": f"Matched: {', '.join(med_hits[:4])}",
            }
        )

    # 4. Recurring complaint frequency (max 10)
    if total_records >= 10 and topic_frequency >= 3:
        share = topic_frequency / max(1, total_records)
        if share >= 0.12 or topic_frequency >= 10:
            score += 10
            factors.append(
                {
                    "factor": "High recurring topic volume",
                    "points": 10,
                    "detail": f"Topic appears {topic_frequency} times ({share * 100:.1f}% of feedback)",
                }
            )
        elif share >= 0.06 or topic_frequency >= 5:
            score += 6
            factors.append(
                {
                    "factor": "Recurring topic volume",
                    "points": 6,
                    "detail": f"Topic appears {topic_frequency} times",
                }
            )

    # 5. Semantic similarity to recurring issues (max 10)
    if similar_issue_count >= 5:
        score += 10
        factors.append(
            {
                "factor": "Strong recurring similarity cluster",
                "points": 10,
                "detail": f"{similar_issue_count} semantically similar complaints found",
            }
        )
    elif similar_issue_count >= 2:
        score += 5
        factors.append(
            {
                "factor": "Similar existing complaints",
                "points": 5,
                "detail": f"{similar_issue_count} semantically similar complaints found",
            }
        )

    # 6. Emerging issue growth bonus (max 12)
    if is_in_emerging_topic and sent != "Positive":
        score += 12
        factors.append(
            {
                "factor": "Active emerging issue spike",
                "points": 12,
                "detail": "Belongs to a rapidly growing complaint topic/category",
            }
        )

    # Positive feedback guardrail: pure praise should not escalate to Critical/High
    if sent == "Positive" and (rating is None or float(rating) >= 4):
        score = min(score, 22.0)

    final_score = round(min(100.0, max(0.0, score)), 1)
    if final_score >= 76:
        level = "Critical"
    elif final_score >= 48:
        level = "High"
    elif final_score >= 25:
        level = "Medium"
    else:
        level = "Low"

    # Keep top influential factors sorted by impact
    factors.sort(key=lambda f: f["points"], reverse=True)
    explanation = "; ".join(
        f"{f['factor']} (+{f['points']})" for f in factors if f["points"] > 0
    ) or "Low-risk routine feedback"

    return {
        "priority": level,
        "priority_score": final_score,
        "method": "rule_based_baseline",
        "explanation": explanation,
        "factors": factors[:5],
    }


def predict_priorities_batch(
    records: Sequence[dict[str, Any]],
    embeddings: np.ndarray | None = None,
    emerging_topics: set[str] | None = None,
    similarity_threshold: float = 0.72,
) -> list[dict[str, Any]]:
    """Score priorities across a batch of feedback records using rule-based baseline."""
    n = len(records)
    if n == 0:
        return []

    topic_counts = Counter(
        str(r.get("topic_name") or "Unassigned") for r in records
    )
    em_topics = emerging_topics or set()

    # Count semantic neighbors for recurring complaint signal
    sim_counts = [0] * n
    if embeddings is not None and embeddings.size > 0 and embeddings.shape[0] == n and n >= 2:
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        unit = embeddings / np.where(norms == 0, 1.0, norms)
        sim_mat = unit @ unit.T
        np.fill_diagonal(sim_mat, -1.0)
        sim_counts = [int((sim_mat[i] >= similarity_threshold).sum()) for i in range(n)]

    outputs: list[dict[str, Any]] = []
    for idx, rec in enumerate(records):
        topic = str(rec.get("topic_name") or "Unassigned")
        cat = str(rec.get("category") or "Unspecified")
        is_emerging = (topic in em_topics) or (cat in em_topics)
        pred = score_rule_based_priority(
            text=str(rec.get("feedback_text", "")),
            sentiment=rec.get("predicted_sentiment") or rec.get("sentiment"),
            rating=rec.get("rating"),
            topic_frequency=topic_counts.get(topic, 1),
            total_records=n,
            similar_issue_count=sim_counts[idx],
            is_in_emerging_topic=is_emerging,
        )
        outputs.append(pred)
    return outputs


class SupervisedPriorityClassifier:
    """Supervised TF-IDF + LogisticRegression classifier for labeled priority data.

    Always records whether training labels were marked synthetic so downstream
    dashboards never confuse demo scores with real-world accuracy.
    """

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.pipeline: Pipeline | None = None
        self.uses_synthetic_labels: bool = False
        self.classes_: list[str] = []

    def fit(
        self,
        texts: Sequence[str],
        labels: Sequence[str],
        uses_synthetic_labels: bool = False,
    ) -> "SupervisedPriorityClassifier":
        unique_classes = sorted(set(labels))
        if len(unique_classes) < 2:
            raise ValueError("Need at least 2 priority classes to train supervised classifier.")
        self.pipeline = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000, sublinear_tf=True)),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=self.random_state,
                    ),
                ),
            ]
        )
        cleaned = [preprocess_for_classical_ml(t) for t in texts]
        self.pipeline.fit(cleaned, list(labels))
        self.uses_synthetic_labels = bool(uses_synthetic_labels)
        self.classes_ = [str(c) for c in self.pipeline.classes_]
        return self

    def predict(self, texts: Sequence[str]) -> list[dict[str, Any]]:
        if self.pipeline is None:
            raise RuntimeError("SupervisedPriorityClassifier is not fitted.")
        cleaned = [preprocess_for_classical_ml(t) for t in texts]
        preds = self.pipeline.predict(cleaned)
        probs = self.pipeline.predict_proba(cleaned)
        out: list[dict[str, Any]] = []
        for idx, lbl in enumerate(preds):
            scores = {str(c): round(float(probs[idx][j]), 4) for j, c in enumerate(self.classes_)}
            out.append(
                {
                    "priority": str(lbl),
                    "confidence": round(float(max(probs[idx])), 4),
                    "scores": scores,
                    "method": "supervised_logistic_regression",
                    "uses_synthetic_labels": self.uses_synthetic_labels,
                }
            )
        return out

    def save(self, path: str | Path) -> Path:
        if self.pipeline is None:
            raise RuntimeError("Cannot save an unfitted SupervisedPriorityClassifier.")
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "random_state": self.random_state,
                "uses_synthetic_labels": self.uses_synthetic_labels,
                "classes_": self.classes_,
                "pipeline": self.pipeline,
            },
            out,
        )
        return out

    @classmethod
    def load(cls, path: str | Path) -> "SupervisedPriorityClassifier":
        payload = joblib.load(Path(path))
        clf = cls(random_state=payload.get("random_state", 42))
        clf.pipeline = payload["pipeline"]
        clf.uses_synthetic_labels = bool(payload.get("uses_synthetic_labels", False))
        clf.classes_ = [str(c) for c in payload["classes_"]]
        return clf
