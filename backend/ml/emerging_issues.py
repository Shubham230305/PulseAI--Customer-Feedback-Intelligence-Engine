"""Algorithmic emerging issue detection module for PulseAI.

Compares a recent current window against prior rolling historical windows of
equal length using:
- Rolling historical mean and standard deviation
- Standardized deviation (z-score)
- Percentage growth over historical baseline
- Minimum sample size guardrail
- Negative sentiment ratio check

Detects:
1. Overall spikes in negative feedback volume
2. Rapidly growing complaint topics / recurring technical problems
3. Newly emerging topics absent (or near-absent) from prior windows

No alerts are predefined or hardcoded.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import pandas as pd


def _z_score(current: float, history_counts: list[float]) -> float:
    if not history_counts:
        return 0.0
    mean = sum(history_counts) / len(history_counts)
    variance = sum((x - mean) ** 2 for x in history_counts) / max(1, len(history_counts))
    std = math.sqrt(variance)
    if std < 1e-6:
        # Handle constant historical baseline sensibly (e.g. [0, 0, 0] -> current=5)
        if current > mean:
            return round((current - mean) / max(1.0, math.sqrt(max(mean, 1.0))), 2)
        return 0.0
    return round((current - mean) / std, 2)


def _pct_change(current: float, baseline_mean: float) -> float | None:
    if baseline_mean <= 0:
        return None  # Indicates newly emerging (infinite relative growth)
    return round((current - baseline_mean) / baseline_mean * 100.0, 1)


def _detect_series_alert(
    title: str,
    related_topic: str,
    current_df: pd.DataFrame,
    hist_window_counts: list[int],
    window_days: int,
    min_count: int,
    z_threshold: float,
    pct_threshold: float,
    require_negative_ratio: float = 0.4,
    is_overall_negative: bool = False,
) -> dict[str, Any] | None:
    current_count = int(len(current_df))
    if current_count < min_count:
        return None

    sent_col = "predicted_sentiment"
    neg_count = int((current_df[sent_col] == "Negative").sum())
    neg_ratio = round(neg_count / current_count, 4) if current_count > 0 else 0.0
    if not is_overall_negative and neg_ratio < require_negative_ratio:
        return None

    hist_floats = [float(x) for x in hist_window_counts]
    baseline_mean = (sum(hist_floats) / len(hist_floats)) if hist_floats else 0.0
    z = _z_score(float(current_count), hist_floats)
    pct = _pct_change(float(current_count), baseline_mean)

    is_new_issue = baseline_mean < 0.5 and current_count >= min_count
    is_spike = (z >= z_threshold) and (pct is None or pct >= pct_threshold)

    if not (is_new_issue or is_spike):
        return None

    # Severity score for ordering alerts
    severity = "Critical" if (z >= 2.5 or (is_new_issue and neg_ratio >= 0.75)) else (
        "High" if (z >= 1.8 or is_new_issue) else "Medium"
    )
    pct_display = "New" if pct is None else f"{pct:+.1f}%"

    explanation = (
        f"In the last {window_days} days, '{related_topic}' recorded {current_count} feedback "
        f"item(s) ({neg_ratio * 100:.0f}% negative) versus a historical average of "
        f"{baseline_mean:.2f} per {window_days}-day window "
        f"(change: {pct_display}, z-score: {z:.2f})."
    )
    if is_new_issue:
        explanation += " Flagged as a newly emerging issue absent from prior baselines."

    # Prioritize negative examples as supporting evidence
    ordered = current_df.copy()
    ordered["_is_neg"] = (ordered[sent_col] == "Negative").astype(int)
    ordered = ordered.sort_values(by=["_is_neg", "date"], ascending=[False, False])
    supporting = [
        {
            "feedback_id": str(row.get("feedback_id", "")),
            "date": str(row.get("date", "")),
            "product": str(row.get("product", "Unspecified")),
            "sentiment": str(row.get(sent_col, "Unknown")),
            "feedback_text": str(row.get("feedback_text", "")),
        }
        for _, row in ordered.head(4).iterrows()
    ]

    return {
        "issue_title": title,
        "related_topic": related_topic,
        "severity": severity,
        "alert_type": "Newly Emerging" if is_new_issue else "Spike",
        "current_count": current_count,
        "historical_count": round(baseline_mean, 2),
        "historical_total": int(sum(hist_window_counts)),
        "change_percentage": pct,
        "z_score": z,
        "negative_sentiment_ratio": neg_ratio,
        "supporting_feedback": supporting,
        "detection_explanation": explanation,
    }


def detect_emerging_issues(
    records: Sequence[dict[str, Any]],
    window_days: int = 14,
    min_count: int = 3,
    z_threshold: float = 1.5,
    pct_threshold: float = 50.0,
) -> dict[str, Any]:
    """Run statistical emerging-issue detection across overall negative volume, topics, and categories."""
    if not records:
        return {
            "alerts": [],
            "window_days": window_days,
            "has_sufficient_data": False,
            "message": "No feedback records available for emerging issue detection.",
        }

    df = pd.DataFrame(list(records))
    if "predicted_sentiment" not in df.columns or df["predicted_sentiment"].isna().all():
        df["predicted_sentiment"] = df.get("sentiment", "Unknown")
    df["predicted_sentiment"] = df["predicted_sentiment"].fillna("Unknown")

    if "topic_name" not in df.columns:
        df["topic_name"] = "Unassigned"
    df["topic_name"] = df["topic_name"].fillna("Unassigned")

    if "category" not in df.columns:
        df["category"] = "Unspecified"
    df["category"] = df["category"].fillna("Unspecified")

    df["_dt"] = pd.to_datetime(df.get("date"), errors="coerce")
    dated = df.dropna(subset=["_dt"]).copy()

    if len(dated) < min_count * 2:
        return {
            "alerts": [],
            "window_days": window_days,
            "has_sufficient_data": False,
            "message": (
                f"Insufficient dated feedback records for window comparison "
                f"(found {len(dated)} dated records; need at least {min_count * 2})."
            ),
        }

    max_dt = dated["_dt"].max()
    min_dt = dated["_dt"].min()
    span_days = int((max_dt - min_dt).days) + 1
    if span_days < window_days * 2:
        # Adapt window gracefully for compact datasets while informing the user
        window_days = max(3, span_days // 2)

    current_start = max_dt - pd.Timedelta(days=window_days - 1)
    current_df = dated[dated["_dt"] >= current_start]

    # Build equal-length rolling historical windows going backwards from current_start
    hist_windows: list[pd.DataFrame] = []
    cursor_end = current_start - pd.Timedelta(days=1)
    while cursor_end >= min_dt and len(hist_windows) < 8:
        cursor_start = cursor_end - pd.Timedelta(days=window_days - 1)
        wdf = dated[(dated["_dt"] >= cursor_start) & (dated["_dt"] <= cursor_end)]
        hist_windows.append(wdf)
        cursor_end = cursor_start - pd.Timedelta(days=1)

    if not hist_windows:
        return {
            "alerts": [],
            "window_days": window_days,
            "has_sufficient_data": False,
            "message": "Time span is too short to form a historical comparison window.",
        }

    alerts: list[dict[str, Any]] = []

    # 1. Check overall negative feedback spike
    curr_neg = current_df[current_df["predicted_sentiment"] == "Negative"]
    hist_neg_counts = [
        int((w["predicted_sentiment"] == "Negative").sum()) for w in hist_windows
    ]
    overall_alert = _detect_series_alert(
        title="Surge in Overall Negative Feedback",
        related_topic="All Feedback (Negative)",
        current_df=curr_neg,
        hist_window_counts=hist_neg_counts,
        window_days=window_days,
        min_count=min_count,
        z_threshold=z_threshold,
        pct_threshold=pct_threshold,
        require_negative_ratio=0.0,
        is_overall_negative=True,
    )
    if overall_alert:
        alerts.append(overall_alert)

    # 2. Check topic-level emerging complaints
    all_topics = sorted(set(dated["topic_name"].unique().tolist()))
    for topic in all_topics:
        if topic in {"Unassigned / Outlier Feedback", "Unassigned"}:
            continue
        curr_t = current_df[current_df["topic_name"] == topic]
        hist_t_counts = [int((w["topic_name"] == topic).sum()) for w in hist_windows]
        alert = _detect_series_alert(
            title=f"Emerging Complaint Topic: {topic}",
            related_topic=topic,
            current_df=curr_t,
            hist_window_counts=hist_t_counts,
            window_days=window_days,
            min_count=min_count,
            z_threshold=z_threshold,
            pct_threshold=pct_threshold,
            require_negative_ratio=0.4,
        )
        if alert:
            alerts.append(alert)

    # 3. Check category-level spikes (e.g., Technical / Delivery / Pricing)
    for cat in sorted(set(dated["category"].unique().tolist())):
        if cat == "Unspecified":
            continue
        curr_c = current_df[current_df["category"] == cat]
        hist_c_counts = [int((w["category"] == cat).sum()) for w in hist_windows]
        alert = _detect_series_alert(
            title=f"Rising {cat} Issues",
            related_topic=cat,
            current_df=curr_c,
            hist_window_counts=hist_c_counts,
            window_days=window_days,
            min_count=min_count,
            z_threshold=z_threshold,
            pct_threshold=pct_threshold,
            require_negative_ratio=0.5,
        )
        if alert:
            alerts.append(alert)

    # Deduplicate by severity ordering
    sev_order = {"Critical": 0, "High": 1, "Medium": 2}
    alerts.sort(
        key=lambda a: (
            sev_order.get(a["severity"], 3),
            -float(a["z_score"]),
            -int(a["current_count"]),
        )
    )

    return {
        "alerts": alerts,
        "window_days": window_days,
        "current_window_start": current_start.date().isoformat(),
        "current_window_end": max_dt.date().isoformat(),
        "historical_windows_count": len(hist_windows),
        "has_sufficient_data": True,
        "message": (
            f"Detected {len(alerts)} emerging issue alert(s) comparing "
            f"{current_start.date().isoformat()} to {max_dt.date().isoformat()} "
            f"against {len(hist_windows)} prior {window_days}-day window(s)."
        ),
    }
