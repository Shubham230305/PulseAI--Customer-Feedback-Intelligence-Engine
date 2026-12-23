"""Unit tests for trend analysis, emerging issue detection, and priority prediction."""

from __future__ import annotations

from ml.emerging_issues import detect_emerging_issues
from ml.priority_prediction import (
    SupervisedPriorityClassifier,
    predict_priorities_batch,
    score_rule_based_priority,
)
from ml.trend_analysis import compute_trends


def test_trends_do_not_fabricate_missing_dates():
    records = [
        {"feedback_id": "1", "feedback_text": "Great", "predicted_sentiment": "Positive", "date": None, "product": "A"},
        {"feedback_id": "2", "feedback_text": "Bad", "predicted_sentiment": "Negative", "date": None, "product": "B"},
    ]
    res = compute_trends(records, granularity="weekly")
    assert res["has_time_series"] is False
    assert res["records_without_dates"] == 2
    assert res["volume_series"] == []
    assert len(res["product_comparison"]) == 2


def test_trends_and_emerging_issue_detects_synthetic_spike(sample_df):
    records = sample_df.to_dict(orient="records")
    for r in records:
        r["predicted_sentiment"] = r["sentiment"]
        r["topic_name"] = r["category"]

    trends = compute_trends(records, granularity="weekly")
    assert trends["has_time_series"] is True
    assert len(trends["volume_series"]) >= 4

    emerging = detect_emerging_issues(records, window_days=14, min_count=3, z_threshold=1.2, pct_threshold=40.0)
    assert emerging["has_sufficient_data"] is True
    assert len(emerging["alerts"]) >= 1
    assert all("detection_explanation" in a and a["supporting_feedback"] for a in emerging["alerts"])


def test_priority_rule_based_and_supervised():
    crit = score_rule_based_priority(
        text="Complete outage: payment fails and charged twice with error 402!",
        sentiment="Negative",
        rating=1,
        is_in_emerging_topic=True,
    )
    low = score_rule_based_priority(
        text="Love the fast shipping and clean UI!",
        sentiment="Positive",
        rating=5,
    )
    assert crit["priority"] == "Critical"
    assert crit["priority_score"] > low["priority_score"]
    assert low["priority"] == "Low"
    assert len(crit["factors"]) >= 1

    batch = predict_priorities_batch(
        [
            {"feedback_text": "App crashes on launch", "predicted_sentiment": "Negative", "rating": 1},
            {"feedback_text": "Fast and reliable!", "predicted_sentiment": "Positive", "rating": 5},
        ]
    )
    assert len(batch) == 2

    clf = SupervisedPriorityClassifier()
    clf.fit(
        ["outage crash payment error", "critical data loss", "love great awesome", "nice fast smooth"],
        ["Critical", "Critical", "Low", "Low"],
        uses_synthetic_labels=True,
    )
    preds = clf.predict(["severe crash outage"])
    assert preds[0]["uses_synthetic_labels"] is True
    assert preds[0]["priority"] in {"Critical", "Low"}
