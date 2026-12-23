"""Clean, minimal shared sidebar for PulseAI."""

from __future__ import annotations

import streamlit as st

from services.api_client import APIError, get_client


def render_sidebar() -> bool:
    """Render sidebar status and analysis controls; return backend availability."""
    client = get_client()
    healthy = False

    with st.sidebar:
        st.divider()
        try:
            health = client.health()
            healthy = health.get("status") == "healthy"
            count = health.get("feedback_count", 0)
            st.success(f"Connected · {count} records")
        except APIError:
            st.error("Backend offline")

        with st.expander("Analysis Settings", expanded=False):
            sentiment_engine = st.selectbox(
                "Sentiment Model",
                options=["transformer", "classical_ml"],
                format_func=lambda x: "RoBERTa (3-class)" if x == "transformer" else "TF-IDF + LogReg",
                key="sb_sentiment_engine",
            )
            topic_method = st.selectbox(
                "Topic Model",
                options=["bertopic", "nmf"],
                format_func=lambda x: "BERTopic" if x == "bertopic" else "TF-IDF + NMF",
                key="sb_topic_method",
            )
            cluster_method = st.selectbox(
                "Clustering",
                options=["kmeans", "hdbscan"],
                format_func=lambda x: "K-Means" if x == "kmeans" else "HDBSCAN",
                key="sb_cluster_method",
            )
            priority_method = st.selectbox(
                "Priority Method",
                options=["rule_based", "supervised_ml"],
                format_func=lambda x: "Rule-Based" if x == "rule_based" else "Supervised ML",
                key="sb_priority_method",
            )

        sentiment_engine = st.session_state.get("sb_sentiment_engine", "transformer")
        topic_method = st.session_state.get("sb_topic_method", "bertopic")
        cluster_method = st.session_state.get("sb_cluster_method", "kmeans")
        priority_method = st.session_state.get("sb_priority_method", "rule_based")

        if st.button("Run Analysis", type="primary", width="stretch", disabled=not healthy):
            with st.spinner("Running analysis pipeline..."):
                try:
                    res = client.run_analysis(
                        {
                            "sentiment_engine": sentiment_engine,
                            "topic_method": topic_method,
                            "cluster_method": cluster_method,
                            "priority_method": priority_method,
                            "include_embeddings": True,
                        }
                    )
                    if res.get("status") == "empty":
                        st.warning(res.get("message"))
                    else:
                        st.success("Analysis updated.")
                        st.rerun()
                except APIError as exc:
                    st.error(str(exc))

        if st.button("Load Demo Dataset", width="stretch", disabled=not healthy):
            with st.spinner("Loading demo dataset..."):
                try:
                    res = client.load_sample_data(replace_existing=True)
                    st.success(res.get("message", "Demo dataset loaded."))
                    st.rerun()
                except APIError as exc:
                    st.error(str(exc))

    return healthy
