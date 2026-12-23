"""Model Evaluation page: sentiment and priority benchmarks, clustering score, and exports."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.charts import confusion_matrix_heatmap, model_comparison_bar
from components.styles import render_page_title
from services.api_client import APIError, get_client

render_page_title(
    "Model Evaluation",
    "Compare classical ML and transformer models on held-out duplicate-aware splits and export evaluation reports.",
)

client = get_client()

c1, c2, c3 = st.columns([1.4, 1, 1])
with c1:
    include_tr = st.checkbox("Include RoBERTa transformer on test split", value=True)
with c2:
    test_size = st.slider("Test split fraction", 0.15, 0.40, 0.25, 0.05)
with c3:
    st.write("")
    run_eval = st.button("Run Evaluation", type="primary", width="stretch")

if run_eval:
    with st.spinner("Running evaluation..."):
        try:
            res = client.run_evaluation(include_transformer=include_tr, test_size=test_size)
            if res.get("status") != "ok":
                st.warning(res.get("message", "Insufficient labeled data."))
            else:
                st.success("Evaluation completed.")
                st.rerun()
        except APIError as exc:
            st.error(str(exc))

try:
    metrics_resp = client.get_metrics()
except APIError as exc:
    st.error(str(exc))
    st.stop()

tab_sent, tab_prio, tab_cluster = st.tabs(
    ["Sentiment Models", "Priority Models", "Clustering & Exports"]
)

with tab_sent:
    if not metrics_resp.get("has_evaluation"):
        st.info("No sentiment evaluation available yet. Click Run Evaluation above.")
    else:
        ev = metrics_resp["evaluation"]
        if ev.get("uses_synthetic_labels"):
            st.warning(ev.get("disclaimer", "Evaluation uses synthetic demonstration labels."))
        st.caption(
            f"Split: {ev.get('split_strategy')} (seed {ev.get('random_seed')}) · "
            f"Train / Test: {ev.get('train_samples')} / {ev.get('test_samples')}"
        )
        if ev.get("transformer_note"):
            st.warning(ev["transformer_note"])

        models = ev.get("models", [])
        if models:
            st.plotly_chart(
                model_comparison_bar(models, "Sentiment Model Comparison"),
                width="stretch",
            )
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Model": m["model_name"],
                            "Accuracy": m["accuracy"],
                            "Macro Precision": m["precision_macro"],
                            "Macro Recall": m["recall_macro"],
                            "Macro F1": m["f1_macro"],
                            "Weighted F1": m["f1_weighted"],
                            "Latency (ms/item)": m["avg_latency_ms_per_item"],
                        }
                        for m in models
                    ]
                ),
                width="stretch",
            )
            st.subheader("Confusion Matrices")
            cols = st.columns(2, gap="large")
            for idx, m in enumerate(models):
                with cols[idx % 2]:
                    st.plotly_chart(
                        confusion_matrix_heatmap(
                            cm=m["confusion_matrix"],
                            labels=m["labels"],
                            title=m["model_name"],
                        ),
                        width="stretch",
                    )

with tab_prio:
    if not metrics_resp.get("has_priority_evaluation"):
        st.info("No priority evaluation available yet. Click Run Evaluation above.")
    else:
        pev = metrics_resp["priority_evaluation"]
        if pev.get("uses_synthetic_labels"):
            st.warning(pev.get("disclaimer", "Priority evaluation uses synthetic demonstration labels."))
        st.caption(
            f"Split: {pev.get('split_strategy')} (seed {pev.get('random_seed')}) · "
            f"Train / Test: {pev.get('train_samples')} / {pev.get('test_samples')}"
        )
        pmodels = pev.get("models", [])
        if pmodels:
            st.plotly_chart(
                model_comparison_bar(pmodels, "Priority Model Comparison"),
                width="stretch",
            )
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Model": m["model_name"],
                            "Accuracy": m["accuracy"],
                            "Macro Precision": m["precision_macro"],
                            "Macro Recall": m["recall_macro"],
                            "Macro F1": m["f1_macro"],
                            "Weighted F1": m["f1_weighted"],
                            "Latency (ms/item)": m["avg_latency_ms_per_item"],
                        }
                        for m in pmodels
                    ]
                ),
                width="stretch",
            )
            st.subheader("Confusion Matrices")
            pcols = st.columns(2, gap="large")
            for idx, m in enumerate(pmodels):
                with pcols[idx % 2]:
                    st.plotly_chart(
                        confusion_matrix_heatmap(
                            cm=m["confusion_matrix"],
                            labels=m["labels"],
                            title=m["model_name"],
                        ),
                        width="stretch",
                    )

with tab_cluster:
    cl = metrics_resp.get("clustering_metrics")
    if cl and cl.get("silhouette_score") is not None:
        m1, m2, m3 = st.columns(3)
        m1.metric("Algorithm", str(cl.get("method", "-")).upper())
        m2.metric("Silhouette Score", f"{cl['silhouette_score']:.4f}")
        m3.metric("Noise Points", cl.get("noise_count", 0))
    else:
        st.info("No clustering metrics yet. Run Analysis from the sidebar.")

    st.divider()
    st.subheader("Download Evaluation Reports")
    d1, d2 = st.columns(2)
    with d1:
        try:
            st.download_button(
                "Sentiment Evaluation (CSV)",
                data=client.export_report("evaluation", "csv"),
                file_name="pulseai_sentiment_evaluation.csv",
                mime="text/csv",
                width="stretch",
            )
            st.download_button(
                "Sentiment Evaluation (JSON)",
                data=client.export_report("evaluation", "json"),
                file_name="pulseai_sentiment_evaluation.json",
                mime="application/json",
                width="stretch",
            )
        except APIError:
            st.caption("Sentiment evaluation export unavailable.")
    with d2:
        try:
            st.download_button(
                "Priority Evaluation (CSV)",
                data=client.export_report("priority_evaluation", "csv"),
                file_name="pulseai_priority_evaluation.csv",
                mime="text/csv",
                width="stretch",
            )
            st.download_button(
                "Priority Evaluation (JSON)",
                data=client.export_report("priority_evaluation", "json"),
                file_name="pulseai_priority_evaluation.json",
                mime="application/json",
                width="stretch",
            )
        except APIError:
            st.caption("Priority evaluation export unavailable.")
