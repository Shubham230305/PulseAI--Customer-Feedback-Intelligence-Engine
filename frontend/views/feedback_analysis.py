"""Feedback Analysis page: single entry, bulk CSV upload, record search, and exports."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.styles import render_page_title
from services.api_client import APIError, get_client

render_page_title(
    "Feedback Analysis",
    "Analyze individual feedback, upload CSV datasets, search stored records, and export results.",
)

client = get_client()

tab_single, tab_upload, tab_records = st.tabs(
    ["Single Entry", "CSV Upload", "Feedback Records"]
)

with tab_single:
    with st.form("single_feedback_form"):
        fb_text = st.text_area(
            "Feedback Text",
            placeholder="Enter customer review, complaint, or support message...",
            height=110,
        )
        c1, c2 = st.columns(2)
        with c1:
            product = st.text_input("Product", value="PulsePay")
            rating = st.selectbox(
                "Rating (optional)",
                options=[None, 1, 2, 3, 4, 5],
                format_func=lambda x: "Not provided" if x is None else f"{x} / 5",
            )
        with c2:
            category = st.selectbox(
                "Category",
                [
                    "Unspecified",
                    "Technical",
                    "Delivery",
                    "Pricing",
                    "Customer Support",
                    "Product Quality",
                    "Reliability",
                ],
            )
            fb_date = st.date_input("Date (optional)", value=None)

        engine = st.radio(
            "Sentiment Model",
            options=["transformer", "classical_ml"],
            horizontal=True,
            format_func=lambda x: "RoBERTa (3-class)" if x == "transformer" else "TF-IDF + LogReg",
        )
        submitted = st.form_submit_button("Analyze Feedback", type="primary")

    if submitted:
        if not fb_text.strip():
            st.warning("Enter feedback text before submitting.")
        else:
            with st.spinner("Analyzing feedback..."):
                try:
                    res = client.create_feedback(
                        {
                            "feedback_text": fb_text.strip(),
                            "product": product.strip() or "Unspecified",
                            "category": category,
                            "rating": rating,
                            "date": fb_date.isoformat() if fb_date else None,
                            "analyze_immediately": True,
                            "sentiment_engine": engine,
                        }
                    )
                    st.success(res.get("message", "Feedback saved."))
                    pred = res.get("prediction", {})
                    if pred.get("sentiment_error"):
                        st.warning(pred["sentiment_error"])

                    sent_info = pred.get("sentiment")
                    prio_info = pred.get("priority")
                    r1, r2 = st.columns(2, gap="large")
                    if sent_info:
                        with r1:
                            with st.container(border=True):
                                st.metric(
                                    "Predicted Sentiment",
                                    sent_info["label"],
                                    f"{sent_info['confidence'] * 100:.1f}% confidence",
                                )
                                score_df = (
                                    pd.DataFrame([sent_info["scores"]])
                                    .T.rename(columns={0: "Probability"})
                                )
                                st.dataframe(score_df, width="stretch")
                    if prio_info:
                        with r2:
                            with st.container(border=True):
                                st.metric(
                                    "Predicted Priority",
                                    prio_info["priority"],
                                    f"Score: {prio_info['priority_score']}/100",
                                )
                                st.write(prio_info["explanation"])
                except APIError as exc:
                    st.error(str(exc))

with tab_upload:
    st.write("Only `feedback_text` is required. Optional columns: `feedback_id`, `date`, `product`, `category`, `rating`, `sentiment`, `priority`.")
    try:
        tpl_bytes = client.download_template()
        st.download_button(
            label="Download CSV Template",
            data=tpl_bytes,
            file_name="feedback_template.csv",
            mime="text/csv",
        )
    except APIError as exc:
        st.warning(f"Template unavailable: {exc}")

    uploaded = st.file_uploader("Upload CSV File", type=["csv"])
    o1, o2, o3 = st.columns(3)
    with o1:
        drop_dups = st.checkbox("Drop duplicate rows", value=False)
    with o2:
        rem_sw = st.checkbox("Remove stopwords (classical ML)", value=False)
    with o3:
        lemmatize = st.checkbox("Lemmatize (classical ML)", value=False)

    if uploaded is not None and st.button("Validate & Import", type="primary"):
        with st.spinner("Validating and importing CSV..."):
            try:
                res = client.upload_csv(
                    filename=uploaded.name,
                    file_bytes=uploaded.getvalue(),
                    drop_duplicates=drop_dups,
                    remove_stopwords=rem_sw,
                    lemmatize=lemmatize,
                )
                st.success(res.get("message", "CSV imported."))
                val = res.get("validation", {})
                k1, k2, k3 = st.columns(3)
                k1.metric("Rows Read", val.get("total_rows_input", 0))
                k2.metric("Rows Stored", val.get("valid_rows_output", 0))
                k3.metric("Duplicates Flagged", val.get("duplicate_rows_detected", 0))
                for warning_msg in val.get("warnings", []):
                    st.warning(warning_msg)
            except APIError as exc:
                st.error(str(exc))

    with st.expander("Clear Stored Feedback"):
        if st.button("Clear All Records"):
            try:
                res = client.clear_feedback()
                st.success(res.get("message", "Cleared."))
                st.rerun()
            except APIError as exc:
                st.error(str(exc))

with tab_records:
    f1, f2, f3 = st.columns([2, 1, 1])
    with f1:
        search = st.text_input("Search text or ID", placeholder="e.g., checkout, delivery, FB-001")
    with f2:
        sent_f = st.selectbox("Sentiment", ["All", "Positive", "Neutral", "Negative"])
    with f3:
        prio_f = st.selectbox("Priority", ["All", "Critical", "High", "Medium", "Low"])

    try:
        res = client.list_feedback(
            search=search or None,
            sentiment=sent_f if sent_f != "All" else None,
            priority=prio_f if prio_f != "All" else None,
        )
        rows = res.get("records", [])
        st.caption(f"Showing {len(rows)} of {res.get('total_in_db', 0)} records.")
        if rows:
            df = pd.DataFrame(rows)
            display_cols = [
                c
                for c in [
                    "feedback_id",
                    "date",
                    "product",
                    "category",
                    "rating",
                    "predicted_sentiment",
                    "sentiment_confidence",
                    "predicted_priority",
                    "priority_score",
                    "topic_name",
                    "feedback_text",
                ]
                if c in df.columns
            ]
            st.dataframe(df[display_cols], width="stretch", height=420)
        else:
            st.info("No feedback matches the selected filters.")
    except APIError as exc:
        st.error(str(exc))

    st.divider()
    st.subheader("Export Data")
    e1, e2, e3 = st.columns(3)
    with e1:
        try:
            st.download_button(
                "Download Feedback (CSV)",
                data=client.export_report("feedback", "csv"),
                file_name="pulseai_feedback.csv",
                mime="text/csv",
                width="stretch",
            )
        except APIError:
            st.caption("Feedback CSV unavailable.")
    with e2:
        try:
            st.download_button(
                "Download Feedback (JSON)",
                data=client.export_report("feedback", "json"),
                file_name="pulseai_feedback.json",
                mime="application/json",
                width="stretch",
            )
        except APIError:
            st.caption("Feedback JSON unavailable.")
    with e3:
        try:
            st.download_button(
                "Download Summary (CSV)",
                data=client.export_report("summary", "csv"),
                file_name="pulseai_summary.csv",
                mime="text/csv",
                width="stretch",
            )
        except APIError:
            st.caption("Summary CSV unavailable.")
