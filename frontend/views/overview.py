"""Overview page: key metrics, sentiment split, feedback trends, and recent records."""

from __future__ import annotations

import streamlit as st

from components.charts import sentiment_donut, volume_trend_chart
from components.styles import render_page_title
from services.api_client import APIError, get_client
from utils.helpers import format_percentage, truncate_text

render_page_title("Overview", "Summary of analyzed customer feedback, sentiment, topics, and active issues.")

client = get_client()

try:
    summary_resp = client.get_summary()
except APIError as exc:
    st.error(str(exc))
    st.stop()

if summary_resp.get("status") != "ok":
    total_fb = summary_resp.get("total_feedback", 0)
    st.info(
        f"{total_fb} record(s) stored. Load the demo dataset or upload a CSV in Feedback Analysis, "
        "then click Run Analysis in the sidebar."
    )
    st.stop()

summary = summary_resp["summary"]

if summary.get("contains_synthetic_data"):
    st.warning("Synthetic demonstration dataset active. Labels are for testing and preview only.")

for warning_msg in summary.get("warnings", []):
    st.warning(warning_msg)

# Balanced 4-column KPI row (native responsive st.metric cards)
m1, m2, m3, m4 = st.columns(4)
m1.metric("Total Feedback", f"{summary.get('total_feedback', 0):,}")
m2.metric("Discovered Topics", summary.get("discovered_topics", 0))
m3.metric(
    "High / Critical Issues",
    summary.get("high_or_critical_count", 0),
    help=f"Critical: {summary.get('priority_counts', {}).get('Critical', 0)}",
)
m4.metric(
    "Emerging Issues",
    summary.get("emerging_issue_count", 0),
    help=f"Negative share: {format_percentage(summary.get('negative_percentage', 0.0))}",
)

st.write("")

col_sent, col_trend = st.columns([1, 1.5], gap="large")
with col_sent:
    st.plotly_chart(
        sentiment_donut(summary.get("sentiment_counts", {})),
        width="stretch",
    )
with col_trend:
    try:
        trends = client.get_trends(granularity="weekly")
        if trends.get("has_time_series") and trends.get("volume_series"):
            st.plotly_chart(volume_trend_chart(trends["volume_series"]), width="stretch")
        else:
            st.info(trends.get("message", "No dated feedback available for trend visualization."))
    except APIError as exc:
        st.error(str(exc))

st.subheader("Recent Feedback")
try:
    fb_resp = client.list_feedback(limit=6)
    rows = fb_resp.get("records", [])
    if not rows:
        st.info("No feedback records stored yet.")
    else:
        for row in rows:
            with st.container(border=True):
                meta_cols = st.columns([3, 1, 1])
                meta_cols[0].caption(
                    f"{row.get('feedback_id', '')} · {row.get('product', 'Unspecified')} · {row.get('date') or 'No date'}"
                )
                meta_cols[1].caption(f"Sentiment: **{row.get('predicted_sentiment') or row.get('sentiment') or 'Unscored'}**")
                meta_cols[2].caption(f"Priority: **{row.get('predicted_priority') or row.get('priority') or 'Unscored'}**")
                st.write(truncate_text(row.get("feedback_text", ""), 260))
except APIError as exc:
    st.error(str(exc))
