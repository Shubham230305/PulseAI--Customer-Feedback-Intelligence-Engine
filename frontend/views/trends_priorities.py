"""Trends & Priorities page: time-series trends, emerging alerts, and priority triage."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from components.charts import (
    PRIORITY_COLORS,
    product_comparison_chart,
    satisfaction_trend_chart,
    volume_trend_chart,
)
from components.styles import render_page_title
from services.api_client import APIError, get_client

render_page_title(
    "Trends & Priorities",
    "Feedback trends over time, statistically detected emerging issues, and prioritized complaints.",
)

client = get_client()

tab_trends, tab_emerging, tab_priorities = st.tabs(
    ["Trends", "Emerging Issues", "Priority Queue"]
)

try:
    all_fb = client.list_feedback().get("records", [])
except APIError as exc:
    st.error(str(exc))
    st.stop()

products = ["All"] + sorted({str(r.get("product") or "Unspecified") for r in all_fb})
topics = ["All"] + sorted({str(r.get("topic_name")) for r in all_fb if r.get("topic_name")})

with tab_trends:
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        granularity = st.selectbox("Granularity", ["daily", "weekly", "monthly"], index=1)
    with f2:
        product = st.selectbox("Product", products, key="tr_product")
    with f3:
        sentiment = st.selectbox("Sentiment", ["All", "Positive", "Neutral", "Negative"], key="tr_sent")
    with f4:
        topic = st.selectbox("Topic", topics, key="tr_topic")

    d1, d2, d3 = st.columns(3)
    with d1:
        priority = st.selectbox("Priority", ["All", "Critical", "High", "Medium", "Low"], key="tr_prio")
    with d2:
        date_start = st.date_input("Start Date", value=None, key="tr_start")
    with d3:
        date_end = st.date_input("End Date", value=None, key="tr_end")

    try:
        trends = client.get_trends(
            granularity=granularity,
            product=product if product != "All" else None,
            sentiment=sentiment if sentiment != "All" else None,
            topic_name=topic if topic != "All" else None,
            priority=priority if priority != "All" else None,
            date_start=date_start.isoformat() if date_start else None,
            date_end=date_end.isoformat() if date_end else None,
        )
        st.caption(trends.get("message", ""))
        if trends.get("has_time_series") and trends.get("volume_series"):
            st.plotly_chart(volume_trend_chart(trends["volume_series"]), width="stretch")
            st.plotly_chart(satisfaction_trend_chart(trends["volume_series"]), width="stretch")

            t_trends = trends.get("topic_trends", [])
            if t_trends:
                tdf = pd.DataFrame(t_trends)
                fig = px.line(
                    tdf,
                    x="period",
                    y="count",
                    color="topic_name",
                    markers=True,
                    title="Topic Frequency Over Time",
                )
                fig.update_layout(
                    height=360,
                    paper_bgcolor="#FFFFFF",
                    plot_bgcolor="#FFFFFF",
                    margin=dict(l=24, r=24, t=48, b=72),
                    legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5, title_text=""),
                )
                fig.update_xaxes(automargin=True, title_text="")
                fig.update_yaxes(automargin=True, gridcolor="#F1F5F9")
                st.plotly_chart(fig, width="stretch")
        else:
            st.info(trends.get("message", "No dated feedback available for trends."))

        p_comp = trends.get("product_comparison", [])
        c_comp = trends.get("category_comparison", [])
        col_p, col_c = st.columns(2, gap="large")
        with col_p:
            if p_comp:
                st.plotly_chart(product_comparison_chart(p_comp, "product"), width="stretch")
                st.dataframe(pd.DataFrame(p_comp), width="stretch")
        with col_c:
            if c_comp:
                st.plotly_chart(product_comparison_chart(c_comp, "category"), width="stretch")
                st.dataframe(pd.DataFrame(c_comp), width="stretch")
    except APIError as exc:
        st.error(str(exc))

with tab_emerging:
    e1, e2, e3, e4 = st.columns(4)
    with e1:
        win_days = st.slider("Window (days)", 3, 30, 14)
    with e2:
        min_cnt = st.slider("Min count", 2, 15, 3)
    with e3:
        z_thr = st.slider("Z-score threshold", 0.5, 4.0, 1.5, 0.1)
    with e4:
        pct_thr = st.slider("Growth % threshold", 10.0, 200.0, 50.0, 10.0)

    em_product = st.selectbox("Filter Product", products, key="em_product")

    try:
        em = client.get_emerging_issues(
            window_days=win_days,
            min_count=min_cnt,
            z_threshold=z_thr,
            pct_threshold=pct_thr,
            product=em_product if em_product != "All" else None,
        )
        st.caption(em.get("message", ""))
        alerts = em.get("alerts", [])
        if not alerts:
            st.info("No emerging issues detected under the current thresholds.")
        else:
            for a in alerts:
                pct_str = "New" if a.get("change_percentage") is None else f"{a['change_percentage']:+.1f}%"
                with st.container(border=True):
                    h1, h2 = st.columns([3, 1])
                    h1.markdown(f"**{a['issue_title']}**")
                    h2.caption(f"Severity: **{a['severity']}** · {a['alert_type']}")
                    st.write(a["detection_explanation"])
                    st.caption(
                        f"Current: {a['current_count']} · Historical avg: {a['historical_count']} · "
                        f"Change: {pct_str} · Z-score: {a['z_score']} · "
                        f"Negative: {a['negative_sentiment_ratio'] * 100:.0f}%"
                    )
                    with st.expander(f"Supporting feedback ({len(a.get('supporting_feedback', []))})"):
                        for ev in a.get("supporting_feedback", []):
                            st.markdown(
                                f"**{ev['feedback_id']}** ({ev['date']} · {ev['product']} · {ev['sentiment']}): {ev['feedback_text']}"
                            )

        st.divider()
        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "Download Alerts (CSV)",
                data=client.export_report("emerging_issues", "csv"),
                file_name="pulseai_emerging_issues.csv",
                mime="text/csv",
            )
        with d2:
            st.download_button(
                "Download Alerts (JSON)",
                data=client.export_report("emerging_issues", "json"),
                file_name="pulseai_emerging_issues.json",
                mime="application/json",
            )
    except APIError as exc:
        st.error(str(exc))

with tab_priorities:
    pm1, pm2 = st.columns([2, 1])
    with pm1:
        prio_method = st.selectbox(
            "Priority Method",
            options=["rule_based", "supervised_ml"],
            format_func=lambda x: "Rule-Based Baseline" if x == "rule_based" else "Supervised ML (TF-IDF + LogReg)",
        )
    with pm2:
        st.write("")
        if st.button("Re-score Priorities", type="primary", width="stretch"):
            with st.spinner("Updating priorities..."):
                try:
                    res = client.run_analysis(
                        {
                            "sentiment_engine": st.session_state.get("sb_sentiment_engine", "transformer"),
                            "topic_method": st.session_state.get("sb_topic_method", "bertopic"),
                            "cluster_method": st.session_state.get("sb_cluster_method", "kmeans"),
                            "priority_method": prio_method,
                            "include_embeddings": True,
                        }
                    )
                    for warning_msg in res.get("summary", {}).get("warnings", []):
                        st.warning(warning_msg)
                    st.success("Priorities updated.")
                    st.rerun()
                except APIError as exc:
                    st.error(str(exc))

    try:
        resp = client.get_priorities()
    except APIError as exc:
        st.error(str(exc))
        st.stop()

    if resp.get("status") != "ok":
        st.info(resp.get("message", "Run Analysis from the sidebar to generate priority scores."))
    else:
        if resp.get("uses_synthetic_labels"):
            st.warning("Supervised priority model uses synthetic demonstration labels.")

        dist = resp.get("distribution", {})
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Critical", dist.get("Critical", 0))
        m2.metric("High", dist.get("High", 0))
        m3.metric("Medium", dist.get("Medium", 0))
        m4.metric("Low", dist.get("Low", 0))

        items = resp.get("items", [])
        df = pd.DataFrame(items)

        c_left, c_right = st.columns(2, gap="large")
        with c_left:
            dist_df = pd.DataFrame(
                [{"Priority": p, "Count": dist.get(p, 0)} for p in ("Critical", "High", "Medium", "Low")]
            )
            fig = px.bar(
                dist_df,
                x="Priority",
                y="Count",
                color="Priority",
                color_discrete_map=PRIORITY_COLORS,
                title="Priority Distribution",
            )
            fig.update_layout(
                height=320,
                showlegend=False,
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
                margin=dict(l=24, r=24, t=48, b=36),
            )
            st.plotly_chart(fig, width="stretch")
        with c_right:
            if not df.empty and "topic_name" in df.columns:
                grp = (
                    df[df["predicted_priority"].isin(["Critical", "High"])]
                    .groupby("topic_name")
                    .size()
                    .reset_index(name="count")
                    .sort_values("count", ascending=False)
                    .head(8)
                )
                if not grp.empty:
                    fig2 = px.bar(
                        grp,
                        x="count",
                        y="topic_name",
                        orientation="h",
                        title="Top Urgent Topics (Critical + High)",
                        color_discrete_sequence=["#B91C1C"],
                        labels={"count": "Count", "topic_name": ""},
                    )
                    fig2.update_layout(
                        height=320,
                        yaxis=dict(autorange="reversed", automargin=True),
                        paper_bgcolor="#FFFFFF",
                        plot_bgcolor="#FFFFFF",
                        margin=dict(l=24, r=24, t=48, b=36),
                    )
                    st.plotly_chart(fig2, width="stretch")

        pf1, pf2 = st.columns(2)
        with pf1:
            prio_filter = st.selectbox("Filter Priority", ["All", "Critical", "High", "Medium", "Low"])
        with pf2:
            prod_filter = st.selectbox(
                "Filter Product",
                ["All"] + sorted({str(i.get("product") or "Unspecified") for i in items}),
                key="pq_product",
            )

        filtered = [
            i
            for i in items
            if (prio_filter == "All" or i.get("predicted_priority") == prio_filter)
            and (prod_filter == "All" or i.get("product") == prod_filter)
        ]

        st.caption(f"Method: {resp.get('method', 'rule_based_baseline')} · {len(filtered)} record(s)")
        for row in filtered[:12]:
            with st.container(border=True):
                h1, h2 = st.columns([3, 1])
                h1.caption(
                    f"{row.get('feedback_id')} · {row.get('product')} · {row.get('topic_name') or 'Unassigned'}"
                )
                h2.caption(f"**{row.get('predicted_priority')}** ({row.get('priority_score')}/100)")
                st.write(row.get("feedback_text", ""))
                st.caption(f"Reason: {row.get('priority_explanation') or '-'}")

        if filtered:
            with st.expander("Full Sortable Priority Table"):
                fdf = pd.DataFrame(filtered)
                cols = [
                    c
                    for c in [
                        "feedback_id",
                        "predicted_priority",
                        "priority_score",
                        "predicted_sentiment",
                        "rating",
                        "product",
                        "topic_name",
                        "date",
                        "priority_explanation",
                    ]
                    if c in fdf.columns
                ]
                st.dataframe(fdf[cols], width="stretch", height=380)
