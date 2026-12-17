import json
import math

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from components.ui import (
    A,
    C,
    V,
    chart,
    get,
    header,
    metrics,
    pathway_names,
    table,
)


def biology():
    header(
        "06 / Biology",
        "Biological interpretation",
        "Ensembl descriptions, Reactome release 98 and exploratory gene-list statistics",
    )
    names = pathway_names()
    needle = st.text_input(
        "Search 146 selected genes by symbol, ID or description", placeholder="e.g. Met"
    )
    genes = get("model_genes", search=needle)
    if not genes.empty:
        freq = get("gene_importance").drop_duplicates(["mission", "feature", "term"])
        freq = freq[freq.mission != "STS-135"].groupby("term").size()
        genes["selections"] = genes.gene_id.map(freq)
        st.caption(
            "Selection counts cover distinct fitted gene lists. RR-9 and STS-135 share the full-development fit."
        )
    table(
        genes[["symbol", "gene_id", "description", "selections", "pathway", "lookup"]]
        if not genes.empty
        else genes,
        "gene annotations",
    )
    st.subheader("Enrichment by mission")
    st.caption(
        "One-sided gene-list overrepresentation · global BH across 84 comparisons. These values cannot establish animal-level significance."
    )
    path = st.selectbox(
        "Filter pathway", ["All", *names], format_func=lambda x: names.get(x, x)
    )
    e = get("enrichment")
    if path != "All":
        e = e[e.term == path]
    e["pathway"] = e.term.map(names)
    table(e.sort_values("q_bh"), "enrichment")
    st.info(
        "RR-1 complement requires caution. Thirteen of 14 hits were immunoglobulin genes. None belonged to the original seven-gene panel. The prefix exclusion was post hoc."
    )
    c = get("contrasts", stage="atlas")
    if path != "All":
        c = c[c.term == path]
    c["pathway"] = c.term.apply(lambda k: names.get(k, k))
    chart(
        px.bar(
            c,
            x="delta",
            y="pathway",
            orientation="h",
            color="tissue",
            barmode="group",
            hover_data=["n", "low", "high"],
            labels={"delta": "Flight − ground · mean log1p CPM", "pathway": ""},
        ),
        610 if path == "All" else 260,
    )
    st.caption(
        "Four flight and four ground animals per tissue. Low and high are deletion ranges. Tissue composition and processing may affect expression."
    )
    table(c, "animal contrasts")


def network():
    header(
        "07 / Biology",
        "Pathway networks",
        "1,145 mapped genes · 14 pathways. Edges represent shared annotations, not regulatory interactions.",
    )
    names = pathway_names()
    edges = get("overlap")
    gene = st.text_input(
        "Find a node by gene symbol, Ensembl ID or pathway", placeholder="e.g. C3"
    )
    members = get("annotations", search=gene)
    if members.empty:
        st.info("No matching annotation. Check the gene or pathway name.")
        return
    path = st.selectbox(
        "Selected pathway", sorted(members.pathway.unique()), format_func=names.get
    )
    k = st.slider("Minimum shared genes", 1, int(edges["count"].max()), 2)
    edges = edges[edges["count"] >= k]
    fig = go.Figure()
    keys = list(names)
    xy = {
        p: (math.cos(i * math.tau / len(keys)), math.sin(i * math.tau / len(keys)))
        for i, p in enumerate(keys)
    }
    for r in edges.itertuples():
        x, y = xy[r.source]
        u, v = xy[r.target]
        fig.add_scatter(
            x=[x, (x + u) / 2, u],
            y=[y, (y + v) / 2, v],
            mode="lines+markers",
            line={
                "width": 1 + 9 * r.jaccard,
                "color": C if path in [r.source, r.target] else "#4b617d",
            },
            marker_size=5,
            text=f"{r.count} genes · Jaccard {r.jaccard:.3f}<br>{r.genes}",
            hoverinfo="text",
        )
    fig.add_scatter(
        x=[x for x, y in xy.values()],
        y=[y for x, y in xy.values()],
        mode="markers+text",
        marker={"size": 17, "color": [A if p == path else V for p in keys]},
        text=[str(i + 1) for i in range(len(keys))],
        textposition="top center",
        hovertext=[names[p] for p in keys],
        hoverinfo="text",
    )
    fig.update_layout(showlegend=False)
    fig.update_xaxes(visible=False, range=[-1.2, 1.2])
    fig.update_yaxes(visible=False, range=[-1.2, 1.2])
    c = st.columns([3, 2])
    with c[0]:
        chart(fig, 455)
    with c[1]:
        st.caption("  \n".join(f"{i + 1} · {names[p]}" for i, p in enumerate(keys)))
    st.markdown(
        f"**{names[path]}** · [Reactome](https://reactome.org/content/detail/{path})"
    )
    table(edges[(edges.source == path) | (edges.target == path)], "shared genes")
    part = get("annotations", pathway=path)
    opts = part.symbol.tolist()
    focus = st.selectbox(
        "Membership neighborhood",
        opts,
        index=opts.index(members[members.pathway == path].symbol.iloc[0]),
    )
    links = get("annotations", symbol=focus)
    st.write(f"{focus} belongs to " + ", ".join(links.name))
    neighborhood = go.Figure()
    for i, r in enumerate(links.itertuples()):
        neighborhood.add_scatter(
            x=[0, 1],
            y=[(len(links) - 1) / 2, i],
            mode="lines+markers+text",
            line={"color": C},
            marker_size=11,
            text=[focus, r.name],
            textposition=["middle left", "middle right"],
            hovertext=[r.gene_id, r.pathway],
            hoverinfo="text",
        )
    neighborhood.update_layout(showlegend=False)
    neighborhood.update_xaxes(visible=False, range=[-0.55, 3.1])
    neighborhood.update_yaxes(visible=False)
    chart(neighborhood, max(150, len(links) * 54))
    table(part[["symbol", "gene_id", "uniprot", "biotype", "protein"]], "membership")


def methods():
    header(
        "09 / Evidence",
        "Methods and provenance",
        "Can frozen liver signatures transfer to a different mission? RR-8 provides a separate exploratory atlas.",
    )
    for title, body in [
        (
            "Cohorts and selection",
            "NASA OSDR liver studies were selected for mouse liver, measured flight and matched ground arms, unique source proxies and shared STAR count identifiers. Preserve RR-6 instrument annotations. Sensitivity omits six flagged rows. RR-9 is a confounded stress cohort.",
        ),
        (
            "Atlas preparation",
            "After sample-specific complexity and mitochondrial QC, 52,996 of 54,296 barcodes remained. No inferred cell identities. Sum counts within animal and tissue, then log1p CPM. The same eight female animals contribute blood, heart ventricles and limb muscle.",
        ),
        (
            "Harmonization and learning",
            "Align 57,186 exact Ensembl mouse identifiers after ERCC removal. Fit scaling, selection and projection on training sources only. Compare prior, logistic variants, linear SVM, random forest and CPU XGBoost. Keep primary and subject-grouped designs separate.",
        ),
        (
            "Replication and leakage controls",
            "Hold out entire missions and separate biological sources. A local protocol preceded STS-135 expression access. Flight 58 and 64 were compared with AEM 40 and 44. No external fitting or tuning. Two per arm gives extremely limited precision.",
        ),
        (
            "Explanation and statistics",
            "Independent SHAP masking uses frozen training rows. Add contributions to the training mean logit. GSEApy overrepresentation uses directional lists of 250 genes from each development mission and BH correction across 84 tests. Correlation and technical confounding limit interpretation.",
        ),
        (
            "Limitations and reproducibility",
            "No calibrated rejection mechanism or operational validation. No foundation model inference. The isolated Phase 4 replay matched 8,175 predictions. Project data are from NASA and NCBI. SpaceBio AI is independent and has no NASA endorsement.",
        ),
    ]:
        with st.expander(title, expanded=title.startswith("Cohorts")):
            st.write(body)
    st.markdown(
        "[NASA OSDR](https://osdr.nasa.gov/) · [NCBI GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM8947776) · [Reactome](https://reactome.org/content/detail/R-MMU-166658) · [Ensembl](https://www.ensembl.org/Mus_musculus/Info/Index) · [SHAP](https://shap.readthedocs.io/en/latest/generated/shap.LinearExplainer.html)"
    )
    table(get("datasets")[["accession", "title", "source"]], "citations")
    table(get("provenance"), "checksums")


def runs():
    header(
        "10 / Evidence",
        "Experiment tracker",
        "Read-only structured records and local MLflow snapshots. Versions and revisions are shown when recorded.",
    )
    d = get("experiments").set_index("phase")
    n = st.segmented_control("Phase", [4, 5, 6, 7], default=7, required=True)
    a = d.loc[n]
    metrics(Recorded_seconds=f"{a.seconds:.2f}", Peak_MiB=f"{a.peak_mib:.1f}")
    st.caption(
        "Phase 4 fit and scoring sums · Phase 5 recorded representation, fit and inference sums · Phases 6–7 timed stages. MLflow logging time is separate."
    )
    st.code(f"Run   {a.run_id}\nGit   {a.git}\nSHA   {a.protocol}", wrap_lines=True)
    for k in ["configuration", "metrics", "versions"]:
        with st.expander(k.title(), expanded=k == "configuration"):
            st.json(json.loads(a[k]))
    table(get("registry"), "model registry")
