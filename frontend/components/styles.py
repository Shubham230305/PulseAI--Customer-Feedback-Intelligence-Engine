"""Minimal enterprise styling for PulseAI (navy, white, slate, subtle teal)."""

from __future__ import annotations

import streamlit as st

PALETTE = {
    "navy": "#0F1E36",
    "teal": "#0D9488",
    "slate": "#475569",
    "slate_muted": "#64748B",
    "border": "#E2E8F0",
    "bg": "#F8FAFC",
    "surface": "#FFFFFF",
    "positive": "#0D9488",
    "neutral": "#64748B",
    "negative": "#B91C1C",
    "critical": "#991B1B",
    "high": "#C2410C",
    "medium": "#B45309",
    "low": "#0D9488",
}


def apply_theme() -> None:
    st.markdown(
        """
        <style>
        /* Hide residual Streamlit chrome without hiding sidebar toggle or nav */
        #MainMenu, footer, [data-testid="stDeployButton"] {
            display: none !important;
        }

        /* Clean page container spacing */
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2.5rem;
            max-width: 1280px;
        }

        /* Crisp sidebar surface with high-contrast controls */
        section[data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }
        section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a[aria-current="page"] {
            background-color: #F0FDFA;
            color: #0F1E36;
            font-weight: 600;
            border-left: 3px solid #0D9488;
        }

        /* Clear readable headings */
        h1, h2, h3 {
            color: #0F1E36;
            letter-spacing: -0.015em;
        }

        /* Native metric card refinement */
        [data-testid="stMetric"] {
            background-color: #FFFFFF;
            padding: 0.9rem 1rem;
            border-radius: 8px;
            border: 1px solid #E2E8F0;
        }
        [data-testid="stMetricLabel"] p {
            color: #475569;
            font-size: 0.82rem;
            font-weight: 600;
        }
        [data-testid="stMetricValue"] {
            color: #0F1E36;
            font-size: 1.6rem;
        }

        /* Subtle tab underline alignment */
        button[data-baseweb="tab"] p {
            font-weight: 500;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_title(title: str, subtitle: str = "") -> None:
    st.title(title)
    if subtitle:
        st.caption(subtitle)
    st.divider()
