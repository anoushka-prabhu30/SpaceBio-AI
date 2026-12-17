"""Static and interactive views of saved Phase 7 evidence."""

from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from .frozen import WARNING, F, P

SHORT = [
    "Respiration",
    "Inositol phosphates",
    "Nucleotides",
    "Energy integration",
    "Porphyrins",
    "Vitamins and cofactors",
    "Nitric oxide",
    "Biological oxidations",
    "Lipids",
    "Amino acids",
    "Carbohydrates",
]
KEYS = [
    "1428517",
    "1483249",
    "15869",
    "163685",
    "189445",
    "196854",
    "202131",
    "211859",
    "556833",
    "71291",
    "71387",
    "166658",
    "168898",
    "913531",
]
NAMES = dict(
    zip(
        ["R-MMU-" + k for k in KEYS],
        SHORT + ["Complement", "Toll-like receptors", "Interferon"],
        strict=True,
    )
)
NAMES.update(
    local_complement="Local complement",
    complement_without_Ig_prefix="Complement excluding Ig prefixes",
)


def heat(d, name, title, unit):
    fig, ax = plt.subplots(figsize=(10, 0.39 * len(d) + 2), layout="constrained")
    v = abs(d.to_numpy()).max()
    im = ax.imshow(d, cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
    ax.set_xticks(range(len(d.columns)), d.columns, fontsize=9)
    ax.set_yticks(range(len(d)), [NAMES[i] for i in d.index])
    for (i, j), x in np.ndenumerate(d.values):
        ax.text(
            j,
            i,
            f"{x:.2f}",
            ha="center",
            va="center",
            fontsize=8,
            color="white" if abs(x) > 0.57 * v else "#132438",
        )
    fig.colorbar(im, ax=ax, label=unit, shrink=0.75)
    ax.set_title(title, loc="left", fontweight="bold", pad=14)
    fig.savefig(F / f"{name}.png", dpi=210)
    plt.close(fig)


def draw(d, net, c):
    a = d[d.feature == P].copy()
    counts = a.groupby("mission").sample_id.nunique()
    a["label"] = a.mission + "\nn=" + a.mission.map(counts).astype(str)
    means = a.groupby(["term", "label", "truth"]).shap.mean().unstack()
    heat(
        (means[1] - means[0]).unstack(),
        "contrast",
        "Flight minus ground · mean pathway contribution",
        "Log odds",
    )
    rr = a[a.mission == "RR-6"].copy()
    rr["arm"] = rr.truth.map({0: "Ground (19)", 1: "Flight (20)"})
    heat(
        rr.pivot_table(index="term", columns="arm", values="shap"),
        "failure",
        "RR-6  ·  all 39 predictions favored flight",
        "Mean log odds contribution",
    )
    sts = a[a.mission == "STS-135"].copy()
    sts["source"] = sts.sample_id.str.split("_").str[-1]
    heat(
        sts.pivot(index="term", columns="source", values="shap")[
            ["G40", "G44", "F58", "F64"]
        ],
        "replication",
        "STS-135  ·  two AEM controls and two flight sources",
        "Log odds contribution",
    )
    b = c[c.stage == "atlas"]
    heat(
        b.pivot(index="term", columns="tissue", values="delta"),
        "atlas",
        "RR-8  ·  four flight and four ground animals per tissue",
        "Flight − ground, log1p CPM",
    )
    a["pathway"] = a.term.map(NAMES)
    a["condition"] = a.truth.map({0: "Ground", 1: "Flight"})
    a["call"] = np.where(a.score > 0, "Flight", "Ground")
    a["outcome"] = np.where(a.call == a.condition, "Correct", "Error")
    fig = px.scatter(
        a,
        x="shap",
        y="pathway",
        color="condition",
        symbol="outcome",
        animation_frame="mission",
        hover_data=["sample_id", "scaled", "coefficient", "probability", "score"],
        range_x=[a.shap.min() - 0.2, a.shap.max() + 0.2],
        labels={"shap": "Contribution to flight log odds", "pathway": ""},
        title="Frozen pathway explanations · choose a mission",
        height=590,
    )
    fig.update_layout(updatemenus=[], transition_duration=0)
    fig.add_vline(x=0, line_dash="dot")
    pos = nx.circular_layout(net)
    graph = go.Figure()
    for u, v, r in net.edges(data=True):
        graph.add_trace(
            go.Scatter(
                x=[pos[u][0], pos[v][0]],
                y=[pos[u][1], pos[v][1]],
                mode="lines",
                line={"width": 1 + 20 * r["jaccard"], "color": "#8aa6b6"},
                hoverinfo="skip",
            )
        )
    graph.add_trace(
        go.Scatter(
            x=[(pos[u][0] + pos[v][0]) / 2 for u, v in net.edges],
            y=[(pos[u][1] + pos[v][1]) / 2 for u, v in net.edges],
            mode="markers",
            marker={"size": 7, "color": "#b35218"},
            hovertext=[
                f"{NAMES[u]} × {NAMES[v]}<br>{r['count']} shared · Jaccard {r['jaccard']:.3f}<br>{r['genes']}"
                for u, v, r in net.edges(data=True)
            ],
            hoverinfo="text",
        )
    )
    graph.add_trace(
        go.Scatter(
            x=[pos[k][0] for k in net],
            y=[pos[k][1] for k in net],
            mode="markers+text",
            text=[NAMES[k] for k in net],
            textposition="top center",
            marker={
                "size": [8 + np.sqrt(net.nodes[k]["size"]) for k in net],
                "color": "#105873",
            },
            hovertext=[f"{k} · {net.nodes[k]['size']} mapped genes" for k in net],
            hoverinfo="text",
        )
    )
    graph.update_layout(
        showlegend=False,
        height=700,
        title="Reactome overlap · hover over orange points for shared genes",
        xaxis={"visible": False, "range": [-1.4, 1.4]},
        yaxis={"visible": False, "range": [-1.2, 1.2]},
    )
    atlas = px.scatter(
        b.assign(pathway=b.term.map(NAMES)),
        x="delta",
        y="pathway",
        color="tissue",
        error_x=b.high - b.delta,
        error_x_minus=b.delta - b.low,
        height=680,
        title="RR-8 · deletion ranges, eight animals per tissue",
        labels={"delta": "Flight − ground, mean log1p CPM", "pathway": ""},
    )
    atlas.add_vline(x=0, line_dash="dot")
    directory = Path("artifacts/phase7")
    directory.mkdir(exist_ok=True, parents=True)
    html = (
        "<meta charset=utf-8><title>SpaceBio · Phase 7</title><h2>SpaceBio AI · Retrospective review</h2><p>"
        + WARNING
        + "</p>"
    )
    for i, plot in enumerate([fig, graph, atlas]):
        html += plot.to_html(
            full_html=False, include_plotlyjs=i == 0, div_id=f"plot{i}"
        )
    (directory / "review.html").write_text(html)
