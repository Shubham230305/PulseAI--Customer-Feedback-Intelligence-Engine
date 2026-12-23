"""Reusable Plotly chart builders with non-overlapping legends and responsive sizing."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from components.styles import PALETTE

SENTIMENT_COLORS = {
    "Positive": PALETTE["positive"],
    "Neutral": PALETTE["neutral"],
    "Negative": PALETTE["negative"],
    "Unknown": "#94A3B8",
}

PRIORITY_COLORS = {
    "Critical": PALETTE["critical"],
    "High": PALETTE["high"],
    "Medium": PALETTE["medium"],
    "Low": PALETTE["low"],
}


def _apply_layout(fig: go.Figure, height: int = 340, legend_bottom: bool = False) -> go.Figure:
    legend_cfg = (
        dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5, title_text="")
        if legend_bottom
        else dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title_text="")
    )
    fig.update_layout(
        height=height,
        margin=dict(l=24, r=24, t=58 if not legend_bottom else 46, b=68 if legend_bottom else 36),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#0F172A", size=12),
        title=dict(font=dict(size=14, color="#0F1E36"), x=0, xanchor="left"),
        legend=legend_cfg,
    )
    fig.update_xaxes(showgrid=False, linecolor="#CBD5E1", automargin=True)
    fig.update_yaxes(gridcolor="#F1F5F9", linecolor="#CBD5E1", automargin=True)
    return fig


def sentiment_donut(counts: dict[str, int]) -> go.Figure:
    labels = ["Positive", "Neutral", "Negative"]
    values = [int(counts.get(lbl, 0)) for lbl in labels]
    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.58,
                marker=dict(colors=[SENTIMENT_COLORS[lbl] for lbl in labels]),
                textinfo="percent",
                hovertemplate="%{label}: %{value} (%{percent})<extra></extra>",
            )
        ]
    )
    fig.update_layout(title="Sentiment Distribution")
    return _apply_layout(fig, height=340, legend_bottom=True)


def volume_trend_chart(volume_series: list[dict[str, Any]]) -> go.Figure:
    df = pd.DataFrame(volume_series)
    fig = go.Figure()
    for col, color in [
        ("positive", PALETTE["positive"]),
        ("neutral", PALETTE["neutral"]),
        ("negative", PALETTE["negative"]),
    ]:
        if col in df.columns:
            fig.add_trace(
                go.Scatter(
                    x=df["period"],
                    y=df[col],
                    mode="lines+markers",
                    name=col.title(),
                    line=dict(color=color, width=2.2),
                    marker=dict(size=5),
                )
            )
    fig.update_layout(title="Sentiment Volume Over Time", xaxis_title="", yaxis_title="Count")
    return _apply_layout(fig, height=340, legend_bottom=True)


def satisfaction_trend_chart(volume_series: list[dict[str, Any]]) -> go.Figure:
    df = pd.DataFrame(volume_series)
    fig = go.Figure(
        data=[
            go.Bar(
                x=df["period"],
                y=df["satisfaction_index"],
                marker_color=[
                    PALETTE["teal"] if v >= 0 else PALETTE["negative"]
                    for v in df["satisfaction_index"]
                ],
                showlegend=False,
            )
        ]
    )
    fig.update_layout(
        title="Net Sentiment Index (-100 to +100)",
        xaxis_title="",
        yaxis_title="Index",
    )
    return _apply_layout(fig, height=300, legend_bottom=False)


def topic_frequency_chart(topics: list[dict[str, Any]]) -> go.Figure:
    clean = [t for t in topics if not t.get("is_outlier")]
    df = pd.DataFrame(clean).sort_values("count", ascending=True).tail(10)
    fig = px.bar(
        df,
        x="count",
        y="name",
        orientation="h",
        color="negative_ratio",
        color_continuous_scale=["#0D9488", "#D97706", "#B91C1C"],
        range_color=[0, 1],
        labels={"count": "Count", "name": "", "negative_ratio": "Neg. Share"},
        title="Top Discovered Topics",
    )
    fig.update_coloraxes(colorbar=dict(thickness=12, title="Neg."))
    return _apply_layout(fig, height=max(320, 38 * len(df) + 90), legend_bottom=False)


def topic_sentiment_stacked(topics: list[dict[str, Any]]) -> go.Figure:
    rows = []
    for t in topics:
        if t.get("is_outlier"):
            continue
        dist = t.get("sentiment_distribution", {})
        rows.append(
            {
                "Topic": t["name"],
                "Positive": dist.get("Positive", 0),
                "Neutral": dist.get("Neutral", 0),
                "Negative": dist.get("Negative", 0),
                "Total": sum(dist.values()),
            }
        )
    df = pd.DataFrame(rows).sort_values("Total", ascending=True).tail(10)
    fig = go.Figure()
    for sent in ("Positive", "Neutral", "Negative"):
        fig.add_trace(
            go.Bar(
                name=sent,
                y=df["Topic"],
                x=df[sent],
                orientation="h",
                marker_color=SENTIMENT_COLORS[sent],
            )
        )
    fig.update_layout(
        barmode="stack",
        title="Topic Sentiment Breakdown",
        xaxis_title="Count",
        yaxis_title="",
    )
    fig = _apply_layout(fig, height=max(340, 38 * len(df) + 110), legend_bottom=False)
    fig.update_layout(
        margin=dict(l=24, r=24, t=84, b=36),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title_text=""),
    )
    return fig


def cluster_scatter(points: list[dict[str, Any]], color_by: str = "cluster_name") -> go.Figure:
    df = pd.DataFrame(points)
    color_map = SENTIMENT_COLORS if color_by == "sentiment" else None
    fig = px.scatter(
        df,
        x="x",
        y="y",
        color=color_by,
        color_discrete_map=color_map,
        hover_data=["feedback_id", "product", "sentiment", "topic_name"],
        title=f"Embedding Projection by {color_by.replace('_', ' ').title()}",
    )
    fig.update_traces(marker=dict(size=8, opacity=0.85, line=dict(width=0.5, color="#FFFFFF")))
    fig.update_layout(xaxis_title="Component 1", yaxis_title="Component 2")
    return _apply_layout(fig, height=440, legend_bottom=True)


def aspect_sentiment_chart(aspects: list[dict[str, Any]]) -> go.Figure:
    rows = []
    for a in aspects:
        d = a["sentiment_distribution"]
        rows.append(
            {
                "Aspect": a["aspect"],
                "Positive": d.get("Positive", 0),
                "Neutral": d.get("Neutral", 0),
                "Negative": d.get("Negative", 0),
            }
        )
    df = pd.DataFrame(rows)
    fig = go.Figure()
    for sent in ("Positive", "Neutral", "Negative"):
        fig.add_trace(
            go.Bar(
                name=sent,
                y=df["Aspect"],
                x=df[sent],
                orientation="h",
                marker_color=SENTIMENT_COLORS[sent],
            )
        )
    fig.update_layout(barmode="stack", title="Aspect Sentiment Distribution", xaxis_title="Mentions")
    return _apply_layout(fig, height=340, legend_bottom=True)


def confusion_matrix_heatmap(cm: list[list[int]], labels: list[str], title: str) -> go.Figure:
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=labels,
            y=labels,
            text=cm,
            texttemplate="%{text}",
            colorscale=[[0, "#F8FAFC"], [0.5, "#99F6E4"], [1, "#0F1E36"]],
            showscale=False,
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Predicted",
        yaxis_title="Actual",
        yaxis=dict(autorange="reversed"),
    )
    return _apply_layout(fig, height=300, legend_bottom=False)


def model_comparison_bar(models: list[dict[str, Any]], title: str = "Model Comparison") -> go.Figure:
    df = pd.DataFrame(models).iloc[::-1]
    fig = go.Figure()
    for metric, label, color in [
        ("accuracy", "Accuracy", PALETTE["navy"]),
        ("f1_macro", "Macro F1", PALETTE["teal"]),
        ("f1_weighted", "Weighted F1", "#64748B"),
    ]:
        fig.add_trace(
            go.Bar(
                name=label,
                y=df["model_name"],
                x=df[metric],
                orientation="h",
                marker_color=color,
            )
        )
    fig.update_layout(
        barmode="group",
        title=title,
        xaxis=dict(range=[0, 1.05], title="Score"),
        yaxis_title="",
    )
    fig = _apply_layout(fig, height=max(320, 72 * len(df) + 110), legend_bottom=False)
    fig.update_layout(
        margin=dict(l=24, r=24, t=84, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title_text=""),
    )
    return fig


def product_comparison_chart(rows: list[dict[str, Any]], group_col: str = "product") -> go.Figure:
    df = pd.DataFrame(rows)
    fig = go.Figure()
    for col, color in [
        ("positive", PALETTE["positive"]),
        ("neutral", PALETTE["neutral"]),
        ("negative", PALETTE["negative"]),
    ]:
        fig.add_trace(go.Bar(name=col.title(), x=df[group_col], y=df[col], marker_color=color))
    fig.update_layout(
        barmode="stack",
        title=f"{group_col.title()} Sentiment Volume",
        yaxis_title="Count",
    )
    return _apply_layout(fig, height=340, legend_bottom=True)
