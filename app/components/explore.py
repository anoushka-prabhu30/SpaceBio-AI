import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from components.ui import (
    ASSETS,
    PRIMARY,
    A,
    C,
    V,
    chart,
    get,
    header,
    metrics,
    pathway_names,
    table,
    warn,
)


def home():
    svg = (ASSETS / "orbit.svg").read_text()
    st.markdown(
        '<div class="hero"><div class="kicker">SpaceBio AI &nbsp; / &nbsp; Mission control</div><h1>Can gene expression predict spaceflight across missions?</h1><p>Explore mouse gene expression across NASA experiments. Compare frozen predictions, trace their drivers and see where they fail.</p>'
        + svg
        + "</div>",
        unsafe_allow_html=True,
    )
    metrics(
        NASA_datasets=8,
        Atlas_barcodes="52,996",
        Atlas_animals=8,
        Liver_training_pool=57,
    )
    left, right = st.columns([1.65, 1])
    with left, st.container(border=True):
        st.subheader("Does performance transfer?")
        st.caption("Balanced accuracy  ·  frozen pathway classifier")
        p = get("predictions", feature=PRIMARY)
        stats = (
            p.assign(correct=p.truth == p.predicted)
            .groupby(["mission", "truth"])
            .correct.mean()
            .groupby(level=0)
            .mean()
        )
        ns = p.groupby("mission").size()
        fig = go.Figure(
            go.Bar(
                x=stats.values,
                y=[f"{m}   ·   {ns[m]}" for m in stats.index],
                orientation="h",
                marker_color=[C, C, A, A, V],
                text=[f"{v:.0%}" for v in stats],
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig.update_xaxes(
            range=[0, 1.17], tickformat=".0%", tickvals=[0, 0.25, 0.5, 0.75, 1]
        )
        fig.update_yaxes(autorange="reversed")
        fig.add_vline(x=0.5, line_dash="dot", line_color="#d4deef")
        chart(fig, 268)
        st.caption(
            "Labels include source counts. Dotted line marks chance. RR-9 is stress-only."
        )
    with right, st.container(border=True):
        st.subheader("Evidence to review")
        st.markdown(
            "**:orange[RR-6   /   Failure]**\n\nAll 19 ground controls were called flight. Confidence filtering kept every error."
        )
        st.divider()
        st.markdown(
            "**:violet[STS-135   /   Replication]**\n\nFour correct calls across two sources per arm. Generalization remains uncertain."
        )
    warn()
    st.subheader("From counts to explanations")
    st.write(
        "NASA OSDR and NCBI GEO → quality control → animal pseudobulk and harmonized liver counts → held-mission evaluation → SHAP and reliability audits."
    )
    st.caption(
        "DuckDB · Parquet · FastAPI · Streamlit · Plotly · scikit-learn · MLflow | Phase 4 replay matched 8,175 predictions. Independent research with public NASA data. No NASA endorsement."
    )


def explorer():
    header(
        "01 / Data",
        "Dataset explorer",
        "Eight NASA studies. Sample counts include excluded records. The same RR-8 animals appear in three tissues.",
    )
    d = get("samples")
    picks = {}
    for row in [
        ["accession", "mission_id", "tissue", "modality"],
        ["condition", "role", "sensitivity"],
    ]:
        for col, k in zip(st.columns(len(row)), row, strict=True):
            picks[k] = col.selectbox(
                k.replace("_id", "").title(),
                ["All", *sorted(d[k].unique())],
                format_func=str,
            )
    for k, v in picks.items():
        if v != "All":
            d = d[d[k] == v]
    if d.empty:
        table(d, "samples")
        return
    metrics(
        Profiles=len(d),
        Sources=d[["mission_id", "animal_id"]].drop_duplicates().shape[0],
        Flight=(d.condition == "Space Flight").sum(),
        Ground=(d.condition == "Ground Control").sum(),
    )
    chart(
        px.histogram(
            d, x="mission_id", color="condition", labels={"mission_id": "Mission"}
        ),
        280,
    )
    for k, g in d.groupby("accession"):
        first = g.iloc[0]
        with st.expander(
            f"{k}   ·   {first.mission_id}   /   {first.tissue}   ·   {len(g)} records"
        ):
            st.write(first.title)
            st.markdown(f"[NASA study]({first.source})")
            st.write(" · ".join(g.reason.unique()))
            st.caption(
                "Duration, strain, handling and sequencing can vary by mission. RR-9 collection year separates arms. Sensitivity retains 51 development records."
            )
    table(d.drop(columns=["title", "source"]), "samples")
    table(
        get("datasets").query(
            "accession in @picks_accessions",
            local_dict={"picks_accessions": d.accession.unique()},
        ),
        "study inventory",
    )


def atlas():
    header(
        "02 / Data",
        "SpaceBio Atlas",
        "52,996 retained barcodes from eight animals. Cells are nested observations. Original cell-type labels are unavailable.",
    )
    c = st.columns(4)
    tissue = c[0].selectbox("Tissue", ["All", *get("tissues").tissue])
    view = c[1].selectbox(
        "Projection", ["UMAP", "PC"], format_func=lambda x: "PCA" if x == "PC" else x
    )
    color = c[2].selectbox(
        "Color",
        ["condition", "animal_id", "sample_id", "technical_batch", "expression"],
    )
    gene = c[3].selectbox("Marker", get("atlas_genes").symbol)
    args = {} if tissue == "All" else {"tissue": tissue}
    d = get("embedding", gene=gene, **args)
    q = get("qc", **args)
    metrics(
        Shown=f"{len(d):,}",
        Retained=f"{q.after.sum():,}",
        Before_QC=f"{q.before.sum():,}",
        Animals=q.animal_id.nunique(),
    )
    fig = px.scatter(
        d,
        x=view + "1",
        y=view + "2",
        color=color,
        color_continuous_scale="Teal",
        hover_data=["sample_id", "tissue", "animal_id", "condition", "expression"],
        render_mode="webgl",
    )
    fig.update_traces(marker_size=4, opacity=0.75)
    chart(fig, 475)
    st.caption(
        f"Combined coordinates · deterministic sampling across every specimen · expression shows raw {gene} counts. Select expression under Color to map this marker."
    )
    chart(
        px.box(
            d,
            x="tissue",
            y="expression",
            color="condition",
            points=False,
            labels={"expression": gene + " · counts per displayed barcode"},
        ),
        270,
    )
    st.subheader("Animal pseudobulk")
    gene_pb = st.text_input(
        "Pseudobulk symbol · full mode supports the entire atlas",
        gene,
        key="symbol_" + gene,
    )
    pb = get("expression", symbol=gene_pb.strip() or gene)
    if pb.empty:
        st.info(
            "Symbol unavailable in this catalog. Check capitalization or use a listed marker."
        )
    else:
        long = pb.melt(
            id_vars=["id", "symbol"], var_name="sample_id", value_name="log1p CPM"
        ).merge(q, on="sample_id")
        chart(
            px.bar(
                long,
                x="animal_id",
                y="log1p CPM",
                color="tissue",
                barmode="group",
                hover_data=["condition", "sample_id"],
            ),
            295,
        )
        table(
            long[
                ["sample_id", "animal_id", "condition", "tissue", "symbol", "log1p CPM"]
            ],
            "pseudobulk",
        )
    names = pathway_names()
    term = st.selectbox("Animal pathway scores", names, format_func=names.get)
    chart(
        px.strip(
            get("profiles", term=term, stage="atlas", **args),
            x="tissue",
            y="value",
            color="truth",
            hover_data=["animal"],
            labels={"value": "Mean log1p CPM", "truth": "Flight = 1"},
        )
    )
    st.subheader("Quality control")
    table(q, "retention")
