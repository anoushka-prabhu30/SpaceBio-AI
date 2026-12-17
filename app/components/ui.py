"""Shared presentation and local/API record adapters."""

import json
import os
from pathlib import Path

import httpx
import pandas as pd
import streamlit as st

from spacebio_ai.services.research import WARNING, Catalog, Query

API = os.getenv("SPACEBIO_API", "")
C = "#53dfcf"
V = "#b796ff"
A = "#ffb76f"
PRIMARY = "pathway_balanced"
LABELS = {
    PRIMARY: "Balanced pathways",
    "top25": "Top 25 genes",
    "stable25": "Stable 25",
    "panels": "Local panels",
}
ASSETS = Path(__file__).resolve().parents[1] / "assets"


@st.cache_resource
def local(mode):
    return Catalog(mode)


@st.cache_data(
    ttl=int(os.getenv("SPACEBIO_CACHE", "120")),
    max_entries=90,
    show_spinner="Reading verified records…",
)
def get(table, limit=5000, gene="", search="", **filters):
    where = {k: str(v) for k, v in filters.items()}
    if API:
        name = {
            "embedding": "atlas/embedding",
            "atlas_genes": "atlas/genes",
            "expression": "atlas/expression",
            "tissues": "atlas/tissues",
        }.get(table, table)
        r = httpx.get(
            API + "/" + name,
            params={
                "limit": limit,
                "gene": gene,
                "search": search,
                "filters": json.dumps(where),
            },
            timeout=10,
            trust_env=False,
        )
        r.raise_for_status()
        data = r.json()["records"]
    else:
        data = (
            local(os.getenv("SPACEBIO_MODE", "portfolio"))
            .find(table, Query(limit=limit, filters=where, gene=gene, search=search))
            .records
        )
    return pd.DataFrame(data)


def header(label, title, caption):
    st.markdown(f'<div class="kicker">{label}</div>', unsafe_allow_html=True)
    st.title(title)
    st.caption(caption)


def warn():
    st.markdown(f'<div class="note">{WARNING}</div>', unsafe_allow_html=True)


def metrics(**items):
    for col, (k, v) in zip(st.columns(len(items)), items.items(), strict=True):
        col.metric(k.replace("_", " "), str(v))


def chart(fig, h=340, key=None):
    fig.update_layout(
        height=h,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#c6d7ee", "family": "Arial", "size": 13},
        margin={"l": 10, "r": 16, "b": 10, "t": 32},
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "title": None},
        colorway=[C, V, A, "#75a4fa", "#ed87a6", "#7bd885"],
    )
    fig.update_xaxes(gridcolor="#203249", zerolinecolor="#67819d")
    fig.update_yaxes(gridcolor="#203249", zerolinecolor="#67819d")
    st.plotly_chart(
        fig,
        theme=None,
        key=key,
        config={
            "displaylogo": False,
            "toImageButtonOptions": {"format": "png", "scale": 2},
        },
    )


def table(d, title):
    if d.empty:
        st.info("No records match these filters. Try a broader selection.")
        return
    st.dataframe(d, hide_index=True, width="stretch", height=min(370, 39 + 35 * len(d)))
    st.download_button(
        "Download CSV · " + title,
        d.to_csv(index=False).encode(),
        title + ".csv",
        "text/csv",
        key="export_" + title,
    )


def pathway_names():
    return dict(zip(get("pathways").pathway, get("pathways").name, strict=True))


def select(options, label, default=None):
    vals = list(options)
    return st.selectbox(
        label, vals, index=vals.index(default) if default in vals else 0
    )


def case(design=None):
    p = get("predictions")
    if design:
        p = p[p.analysis == design]
    c = st.columns([1, 1.3, 2])
    with c[0]:
        mission = select(sorted(p.mission.unique()), "Mission", "RR-6")
    with c[1]:
        model = st.selectbox("Model family", LABELS, format_func=LABELS.get)
    sub = (
        p[(p.mission == mission) & (p.feature == model)]
        .sort_values(["truth", "sample_id"])
        .set_index("sample_id")
    )
    with c[2]:
        sid = st.selectbox("Frozen specimen", sub.index)
    return sub.loc[sid], sid
