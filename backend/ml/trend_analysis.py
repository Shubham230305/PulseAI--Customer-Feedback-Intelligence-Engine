"""Time-series trend and segment comparison module for PulseAI.

Strictly avoids fabricating timestamps when dates are missing: records without
valid dates are excluded from time-series aggregations and transparently
counted in `records_without_dates`.
"""

from __future__ import annotations

from typing import Any, Literal, Sequence

import pandas as pd


def _apply_filters(
    df: pd.DataFrame,
    date_start: str | None = None,
    date_end: str | None = None,
    sentiment: str | None = None,
    product: str | None = None,
    topic_name: str | None = None,
    priority: str | None = None,
) -> pd.DataFrame:
    out = df.copy()
    if sentiment and sentiment != "All" and "predicted_sentiment" in out.columns:
        out = out[out["predicted_sentiment"] == sentiment]
    if product and product != "All" and "product" in out.columns:
        out = out[out["product"] == product]
    if topic_name and topic_name != "All" and "topic_name" in out.columns:
        out = out[out["topic_name"] == topic_name]
    if priority and priority != "All" and "predicted_priority" in out.columns:
        out = out[out["predicted_priority"] == priority]
    if "date" in out.columns:
        parsed_dates = pd.to_datetime(out["date"], errors="coerce")
        if date_start:
            start_dt = pd.to_datetime(date_start, errors="coerce")
            if not pd.isna(start_dt):
                out = out[parsed_dates >= start_dt]
                parsed_dates = pd.to_datetime(out["date"], errors="coerce")
        if date_end:
            end_dt = pd.to_datetime(date_end, errors="coerce")
            if not pd.isna(end_dt):
                out = out[parsed_dates <= end_dt]
    return out


def compute_trends(
    records: Sequence[dict[str, Any]],
    granularity: Literal["daily", "weekly", "monthly"] = "weekly",
    date_start: str | None = None,
    date_end: str | None = None,
    sentiment: str | None = None,
    product: str | None = None,
    topic_name: str | None = None,
    priority: str | None = None,
) -> dict[str, Any]:
    """Compute time-series trends and product/category comparisons."""
    if not records:
        return {
            "granularity": granularity,
            "total_records": 0,
            "records_with_dates": 0,
            "records_without_dates": 0,
            "has_time_series": False,
            "message": "No feedback records available for trend analysis.",
            "volume_series": [],
            "topic_trends": [],
            "product_comparison": [],
            "category_comparison": [],
        }

    df = pd.DataFrame(list(records))
    # Unify sentiment column preference: predicted_sentiment -> sentiment
    if "predicted_sentiment" not in df.columns or df["predicted_sentiment"].isna().all():
        df["predicted_sentiment"] = df.get("sentiment", "Unknown")
    df["predicted_sentiment"] = df["predicted_sentiment"].fillna("Unknown")

    if "predicted_priority" not in df.columns:
        df["predicted_priority"] = df.get("priority", None)
    if "topic_name" not in df.columns:
        df["topic_name"] = "Unassigned"
    df["topic_name"] = df["topic_name"].fillna("Unassigned")
    if "product" not in df.columns:
        df["product"] = "Unspecified"
    df["product"] = df["product"].fillna("Unspecified")
    if "category" not in df.columns:
        df["category"] = "Unspecified"
    df["category"] = df["category"].fillna("Unspecified")

    filtered = _apply_filters(
        df,
        date_start=date_start,
        date_end=date_end,
        sentiment=sentiment,
        product=product,
        topic_name=topic_name,
        priority=priority,
    )

    total_records = len(filtered)
    if total_records == 0:
        return {
            "granularity": granularity,
            "total_records": 0,
            "records_with_dates": 0,
            "records_without_dates": 0,
            "has_time_series": False,
            "message": "No feedback matches the selected filters.",
            "volume_series": [],
            "topic_trends": [],
            "product_comparison": [],
            "category_comparison": [],
        }

    # Product & category comparisons operate on all filtered records (even undated)
    def _group_comparison(col: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for grp_val, g in filtered.groupby(col):
            cnt = len(g)
            pos = int((g["predicted_sentiment"] == "Positive").sum())
            neu = int((g["predicted_sentiment"] == "Neutral").sum())
            neg = int((g["predicted_sentiment"] == "Negative").sum())
            denom = pos + neu + neg
            sat_index = round((pos - neg) / denom * 100.0, 2) if denom > 0 else 0.0
            avg_rating = (
                round(float(pd.to_numeric(g["rating"], errors="coerce").dropna().mean()), 2)
                if "rating" in g.columns and pd.to_numeric(g["rating"], errors="coerce").notna().any()
                else None
            )
            rows.append(
                {
                    col: str(grp_val),
                    "total": cnt,
                    "positive": pos,
                    "neutral": neu,
                    "negative": neg,
                    "negative_ratio": round(neg / denom, 4) if denom > 0 else 0.0,
                    "satisfaction_index": sat_index,
                    "avg_rating": avg_rating,
                }
            )
        rows.sort(key=lambda r: r["total"], reverse=True)
        return rows

    product_comp = _group_comparison("product")
    category_comp = _group_comparison("category")

    # Time-series strictly requires valid timestamps
    filtered["_dt"] = pd.to_datetime(filtered.get("date"), errors="coerce")
    dated = filtered.dropna(subset=["_dt"]).copy()
    records_with_dates = len(dated)
    records_without_dates = total_records - records_with_dates

    if dated.empty:
        return {
            "granularity": granularity,
            "total_records": total_records,
            "records_with_dates": 0,
            "records_without_dates": records_without_dates,
            "has_time_series": False,
            "message": (
                "No valid timestamps are present in the selected records. "
                "Date-based trends are intentionally omitted rather than fabricated."
            ),
            "volume_series": [],
            "topic_trends": [],
            "product_comparison": product_comp,
            "category_comparison": category_comp,
        }

    if granularity == "daily":
        dated["period"] = dated["_dt"].dt.strftime("%Y-%m-%d")
    elif granularity == "monthly":
        dated["period"] = dated["_dt"].dt.to_period("M").dt.start_time.dt.strftime("%Y-%m-%d")
    else:
        dated["period"] = dated["_dt"].dt.to_period("W").dt.start_time.dt.strftime("%Y-%m-%d")

    volume_series: list[dict[str, Any]] = []
    for period, g in dated.groupby("period"):
        pos = int((g["predicted_sentiment"] == "Positive").sum())
        neu = int((g["predicted_sentiment"] == "Neutral").sum())
        neg = int((g["predicted_sentiment"] == "Negative").sum())
        denom = pos + neu + neg
        avg_rating = (
            round(float(pd.to_numeric(g["rating"], errors="coerce").dropna().mean()), 2)
            if "rating" in g.columns and pd.to_numeric(g["rating"], errors="coerce").notna().any()
            else None
        )
        # Satisfaction proxy in [-100, +100] (Net Sentiment Score)
        sat_index = round((pos - neg) / denom * 100.0, 2) if denom > 0 else 0.0
        volume_series.append(
            {
                "period": str(period),
                "total": int(len(g)),
                "positive": pos,
                "neutral": neu,
                "negative": neg,
                "negative_ratio": round(neg / denom, 4) if denom > 0 else 0.0,
                "satisfaction_index": sat_index,
                "avg_rating": avg_rating,
            }
        )
    volume_series.sort(key=lambda r: r["period"])

    # Topic frequency trends (top 6 most frequent topics over time)
    top_topics = dated["topic_name"].value_counts().head(6).index.tolist()
    topic_trends: list[dict[str, Any]] = []
    for (period, tname), g in dated[dated["topic_name"].isin(top_topics)].groupby(
        ["period", "topic_name"]
    ):
        topic_trends.append(
            {
                "period": str(period),
                "topic_name": str(tname),
                "count": int(len(g)),
                "negative_count": int((g["predicted_sentiment"] == "Negative").sum()),
            }
        )
    topic_trends.sort(key=lambda r: (r["period"], r["topic_name"]))

    return {
        "granularity": granularity,
        "total_records": total_records,
        "records_with_dates": records_with_dates,
        "records_without_dates": records_without_dates,
        "has_time_series": True,
        "message": (
            f"Computed {granularity} trends from {records_with_dates} dated record(s)"
            + (
                f" ({records_without_dates} undated record(s) excluded from timeline)."
                if records_without_dates > 0
                else "."
            )
        ),
        "volume_series": volume_series,
        "topic_trends": topic_trends,
        "product_comparison": product_comp,
        "category_comparison": category_comp,
    }
