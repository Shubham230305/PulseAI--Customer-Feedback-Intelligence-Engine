"""Topic & Semantic Intelligence page: topics, clustering, ABSA, and similarity search."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.charts import (
    aspect_sentiment_chart,
    cluster_scatter,
    topic_frequency_chart,
    topic_sentiment_stacked,
)
from components.styles import render_page_title
from services.api_client import APIError, get_client

render_page_title(
    "Topic & Semantic Intelligence",
    "Automated topic discovery, embedding clustering, aspect-based sentiment, and similarity search.",
)

client = get_client()

tab_topics, tab_clusters, tab_aspects, tab_search = st.tabs(
    ["Topics", "Semantic Clusters", "Aspect Sentiment", "Similarity Search"]
)

with tab_topics:
    c1, c2 = st.columns([2, 1])
    with c1:
        method = st.selectbox(
            "Topic Modeling Method",
            ["bertopic", "nmf"],
            format_func=lambda x: "BERTopic" if x == "bertopic" else "TF-IDF + NMF",
        )
    n_topics = 6
    if method == "nmf":
        n_topics = st.slider("NMF Topics", 2, 12, 6)
    with c2:
        st.write("")
        if st.button("Run Topic Model", type="primary", width="stretch"):
            with st.spinner("Running topic modeling..."):
                try:
                    res = client.run_analysis(
                        {
                            "sentiment_engine": st.session_state.get("sb_sentiment_engine", "transformer"),
                            "topic_method": method,
                            "n_topics": n_topics,
                            "cluster_method": st.session_state.get("sb_cluster_method", "kmeans"),
                            "priority_method": st.session_state.get("sb_priority_method", "rule_based"),
                            "include_embeddings": True,
                        }
                    )
                    if res.get("status") == "empty":
                        st.warning(res.get("message"))
                    else:
                        st.success("Topics updated.")
                        st.rerun()
                except APIError as exc:
                    st.error(str(exc))

    try:
        resp = client.get_topics()
        topics = resp.get("topics", [])
        if resp.get("status") != "ok" or not topics:
            st.info(resp.get("message", "No topic analysis found yet. Run Analysis from the sidebar."))
        else:
            st.caption(f"Method: {str(resp.get('method', '')).upper()} · Outliers: {resp.get('outlier_count', 0)}")
            g1, g2 = st.columns(2, gap="large")
            with g1:
                st.plotly_chart(topic_frequency_chart(topics), width="stretch")
            with g2:
                st.plotly_chart(topic_sentiment_stacked(topics), width="stretch")

            st.subheader("Topic Details")
            for t in topics:
                suffix = " (Outliers)" if t.get("is_outlier") else ""
                with st.expander(
                    f"Topic {t['topic_id']}: {t['name']}{suffix} — {t['count']} items · {t['negative_ratio'] * 100:.0f}% negative"
                ):
                    if t.get("keywords"):
                        st.write(f"**Keywords:** {', '.join(t['keywords'])}")
                    dist = t.get("sentiment_distribution", {})
                    st.write(
                        f"**Sentiment:** Positive {dist.get('Positive', 0)} · "
                        f"Neutral {dist.get('Neutral', 0)} · Negative {dist.get('Negative', 0)}"
                    )
                    for quote in t.get("representative_feedback", []):
                        st.markdown(f"> {quote}")

            st.divider()
            d1, d2 = st.columns(2)
            with d1:
                st.download_button(
                    "Download Topics (CSV)",
                    data=client.export_report("topics", "csv"),
                    file_name="pulseai_topics.csv",
                    mime="text/csv",
                )
            with d2:
                st.download_button(
                    "Download Topics (JSON)",
                    data=client.export_report("topics", "json"),
                    file_name="pulseai_topics.json",
                    mime="application/json",
                )
    except APIError as exc:
        st.error(str(exc))

with tab_clusters:
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        c_method = st.selectbox("Algorithm", ["kmeans", "hdbscan"], format_func=lambda x: x.upper())
    with k2:
        n_clusters = st.slider("K-Means Clusters", 2, 12, 6, disabled=(c_method != "kmeans"))
    with k3:
        proj = st.selectbox("Projection", ["pca", "umap"], format_func=lambda x: x.upper())
    with k4:
        st.write("")
        if st.button("Re-cluster", type="primary", width="stretch"):
            with st.spinner("Clustering embeddings..."):
                try:
                    client.run_analysis(
                        {
                            "sentiment_engine": st.session_state.get("sb_sentiment_engine", "transformer"),
                            "topic_method": st.session_state.get("sb_topic_method", "bertopic"),
                            "cluster_method": c_method,
                            "n_clusters": n_clusters,
                            "projection_method": proj,
                            "priority_method": st.session_state.get("sb_priority_method", "rule_based"),
                            "include_embeddings": True,
                        }
                    )
                    st.success("Clusters updated.")
                    st.rerun()
                except APIError as exc:
                    st.error(str(exc))

    try:
        resp = client.get_clusters()
        points = resp.get("points", [])
        clusters = resp.get("clusters", [])
        if resp.get("status") != "ok" or not points:
            st.info(resp.get("message", "No cluster data available yet. Run Analysis from the sidebar."))
        else:
            sil = resp.get("silhouette_score")
            m1, m2, m3 = st.columns(3)
            m1.metric("Algorithm", str(resp.get("method", "-")).upper())
            m2.metric("Silhouette Score", f"{sil:.3f}" if sil is not None else "N/A")
            m3.metric("Noise Points", resp.get("noise_count", 0))

            color_by = st.radio(
                "Color points by",
                ["cluster_name", "sentiment", "product", "topic_name"],
                horizontal=True,
                format_func=lambda x: x.replace("_", " ").title(),
            )
            st.plotly_chart(cluster_scatter(points, color_by=color_by), width="stretch")

            st.subheader("Cluster Summaries")
            for cl in clusters:
                with st.expander(
                    f"Cluster {cl['cluster_id']}: {cl['name']} — {cl['size']} items · Dominant: {cl['dominant_sentiment']}"
                ):
                    if cl.get("keywords"):
                        st.write(f"**Keywords:** {', '.join(cl['keywords'])}")
                    for rep in cl.get("representative_feedback", []):
                        st.markdown(f"> {rep}")

            pairs = resp.get("near_duplicates", [])
            if pairs:
                with st.expander(f"Near-Duplicate Pairs ({len(pairs)})"):
                    st.dataframe(pd.DataFrame(pairs), width="stretch")
    except APIError as exc:
        st.error(str(exc))

with tab_aspects:
    try:
        asp_resp = client.get_aspects()
        aspects = asp_resp.get("aspects", [])
        if asp_resp.get("documentation"):
            st.caption(asp_resp["documentation"])
        if not aspects:
            st.info(asp_resp.get("message", "No aspect mentions detected."))
        else:
            st.plotly_chart(aspect_sentiment_chart(aspects), width="stretch")
            for a in aspects:
                with st.expander(
                    f"{a['aspect']} — {a['mentions']} mentions · Net score: {a['net_sentiment_score']:+.2f}"
                ):
                    d = a["sentiment_distribution"]
                    st.write(
                        f"Positive: {d.get('Positive', 0)} · Neutral: {d.get('Neutral', 0)} · Negative: {d.get('Negative', 0)}"
                    )
                    for ex in a.get("representative_feedback", []):
                        st.markdown(f"**{ex['sentiment']}** ({ex.get('feedback_id', '')}): {ex.get('feedback_text', '')}")
    except APIError as exc:
        st.error(str(exc))

with tab_search:
    with st.form("similarity_form"):
        query = st.text_input(
            "Search query",
            placeholder="e.g., customer billed twice during failed checkout payment",
        )
        s1, s2 = st.columns(2)
        with s1:
            top_k = st.slider("Top results", 1, 20, 6)
        with s2:
            min_score = st.slider("Minimum cosine similarity", 0.0, 0.95, 0.25, 0.05)
        go_search = st.form_submit_button("Search Similar Feedback", type="primary")

    if go_search:
        if not query.strip():
            st.warning("Enter a search query.")
        else:
            with st.spinner("Searching similar feedback..."):
                try:
                    res = client.similarity_search(query.strip(), top_k=top_k, min_score=min_score)
                    matches = res.get("results", [])
                    if not matches:
                        st.info("No feedback matched above the similarity threshold.")
                    else:
                        st.caption(f"Found {len(matches)} match(es).")
                        for m in matches:
                            with st.container(border=True):
                                h1, h2 = st.columns([3, 1])
                                h1.caption(
                                    f"{m.get('feedback_id')} · {m.get('product', 'Unspecified')} · "
                                    f"{m.get('predicted_sentiment') or m.get('sentiment') or 'Unscored'}"
                                )
                                h2.caption(f"Similarity: **{m.get('similarity_score', 0):.3f}**")
                                st.write(m.get("feedback_text", ""))
                except APIError as exc:
                    st.error(str(exc))
