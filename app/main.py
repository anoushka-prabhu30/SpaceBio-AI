import os

import httpx
import streamlit as st
from components import evidence, explore, models
from components.ui import API, ASSETS

st.set_page_config(
    page_title="SpaceBio AI", layout="wide", page_icon=":material/orbit:"
)
st.markdown(
    "<style>" + (ASSETS / "theme.css").read_text() + "</style>", unsafe_allow_html=True
)
groups = {
    "Workspace": [
        ("Mission control", "space_dashboard", explore.home),
        ("Dataset explorer", "database", explore.explorer),
        ("SpaceBio Atlas", "scatter_plot", explore.atlas),
    ],
    "Machine learning": [
        ("SpaceBio Predict", "model_training", models.predict),
        ("Benchmarks", "leaderboard", models.benchmark),
        ("SpaceBio Explain", "account_tree", models.explain),
    ],
    "Research": [
        ("SpaceBio Biology", "biotech", evidence.biology),
        ("Pathway networks", "hub", evidence.network),
        ("Reliability", "health_and_safety", models.reliability),
    ],
    "Project": [
        ("Methodology", "menu_book", evidence.methods),
        ("Experiments", "experiment", evidence.runs),
    ],
}
pages = {
    k: [
        st.Page(
            fn,
            title=title,
            icon=f":material/{icon}:",
            url_path=fn.__name__,
            default=fn == explore.home,
        )
        for title, icon, fn in v
    ]
    for k, v in groups.items()
}
nav = st.navigation(pages, position="hidden")
with st.sidebar:
    st.markdown(
        '<div class="brand"><svg width="37" height="39" viewBox="0 0 40 40"><g fill="none" stroke-width="2.2"><ellipse cx="20" cy="20" rx="20" ry="8" stroke="#53dfcf" transform="rotate(-45 20 20)"/><ellipse cx="20" cy="20" rx="20" ry="8" stroke="#ab94ff" transform="rotate(45 20 20)"/></g><circle cx="20" cy="20" r="3" fill="white"/></svg><span>SpaceBio <b>AI</b></span></div>',
        unsafe_allow_html=True,
    )
    for name, items in pages.items():
        st.markdown(f'<div class="group">{name}</div>', unsafe_allow_html=True)
        for page in items:
            st.page_link(page)
    mode = os.getenv("SPACEBIO_MODE", "portfolio")
    st.markdown(
        f'<div class="signal"><b>●</b> {mode} · {"API" if API else "Local"}<br>Research only</div>',
        unsafe_allow_html=True,
    )
try:
    nav.run()
except (httpx.HTTPError, OSError, ValueError):
    st.error(
        "Cannot read the verified catalog. Check the local services and rebuild missing artifacts."
    )
