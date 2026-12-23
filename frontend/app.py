"""PulseAI Streamlit entry point with five-page navigation."""

from __future__ import annotations

import streamlit as st

from components.sidebar import render_sidebar
from components.styles import apply_theme

st.set_page_config(
    page_title="PulseAI",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_theme()

pages = [
    st.Page("views/overview.py", title="Overview", default=True),
    st.Page("views/feedback_analysis.py", title="Feedback Analysis"),
    st.Page("views/topic_semantic.py", title="Topic & Semantic Intelligence"),
    st.Page("views/trends_priorities.py", title="Trends & Priorities"),
    st.Page("views/model_evaluation.py", title="Model Evaluation"),
]

selected_page = st.navigation(pages, position="hidden")

with st.sidebar:
    st.markdown("### PulseAI")
    st.caption("Customer Feedback Intelligence")
    st.divider()
    for page in pages:
        st.page_link(page, label=page.title, width="stretch")

render_sidebar()
selected_page.run()
