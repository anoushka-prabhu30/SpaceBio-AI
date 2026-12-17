import json

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from components.ui import (
    LABELS,
    PRIMARY,
    A,
    C,
    V,
    case,
    chart,
    get,
    header,
    metrics,
    pathway_names,
    select,
    table,
    warn,
)


def predict():
    header(
        "03 / Models",
        "SpaceBio Predict",
        "Inspect an existing held-out prediction. No live inference or uploads.",
    )
    warn()
    design = st.selectbox(
        "Evaluation design",
        ["primary", "external", "stress"],
        format_func=lambda k: {
            "primary": "Leave one mission out",
            "stress": "RR-9 stress only",
            "external": "Independent STS-135",
        }[k],
    )
    a, sid = case(design)
    label = ["Ground", "Flight"]
    metrics(
        Actual=label[a.truth],
        Model_call=label[a.predicted],
        Uncalibrated="< 1.000" if a.probability > 0.9995 else f"{a.probability:.3f}",
        Threshold="> 0.500",
    )
    if a.truth != a.predicted:
        st.error(
            "Incorrect classification · this specimen was misclassified by the frozen model."
        )
    else:
        st.info(
            "Correct on this specimen. Reliability on a new mission remains unknown."
        )
    model = get("models", feature=a.feature).iloc[0]
    st.caption(
        f"{model.representation} · {model.coverage} · {a.training_n} training sources · logit {a.score:.3f}"
    )
    d = get("predictions", sample_id=sid)
    chart(
        px.bar(
            d,
            x="probability",
            y="feature",
            orientation="h",
            color="feature",
            text_auto=".3f",
            range_x=[0, 1],
            labels={"probability": "Uncalibrated flight probability", "feature": ""},
        )
        .add_vline(x=0.5, line_dash="dot")
        .update_layout(showlegend=False),
        250,
    )
    st.subheader("Evaluation evidence")
    perf = (
        get("metrics", feature=a.feature, analysis=design, model="l2")
        if design == "external"
        else get(
            "folds",
            feature=a.feature,
            analysis=design,
            model="l2",
            fold="stress_only" if design == "stress" else "mission_" + a.mission,
        )
    )
    table(perf, "evaluation")
    st.caption(
        "Shift diagnostics refer to the balanced pathway space only, regardless of the selected model."
    )
    table(get("distances", sample_id=sid), "shift")
    st.caption(
        "Try RR-6 ground specimens for failures. On STS-135, G40 sits close to the threshold and Top25 calls every source flight."
    )
    with st.expander("Model card"):
        st.markdown(model.card)


def benchmark():
    from sklearn.metrics import precision_recall_curve, roc_curve

    header(
        "04 / Models",
        "Model benchmarks",
        "The independent Phase 4 replay matched 8,175 saved predictions. Identical predictions can still be wrong.",
    )
    c = st.columns(3)
    design = c[0].selectbox(
        "Evaluation",
        ["primary", "grouped", "sensitivity", "stress", "external", "controls"],
        format_func=lambda v: {
            "primary": "Mission held out",
            "grouped": "Subject grouped",
            "sensitivity": "Sensitivity",
            "stress": "RR-9 stress",
            "external": "STS-135 replication",
            "controls": "Negative controls",
        }[v],
    )
    board = get("metrics", analysis=design)
    avg = c[1].selectbox("Aggregation", board.average.unique())
    measure = c[2].selectbox(
        "Metric", ["auroc", "balanced_accuracy", "ap", "mcc", "brier"]
    )
    st.caption(
        "Macro gives folds equal weight. Pooled scores combine held-out sources. AP is stepwise precision–recall area. Lower Brier is better. Margin-only SVM has no Brier value."
    )
    d = board[board.average == avg]
    c = st.columns(2)
    with c[0]:
        model = select(d.model.unique(), "Algorithm", "l2")
    with c[1]:
        feature = select(
            d[d.model == model].feature.unique(), "Representation", PRIMARY
        )
    row = d[(d.model == model) & (d.feature == feature)].iloc[0]
    metrics(
        Sources=int(row.n),
        AUROC=f"{row.auroc:.3f}",
        Balanced_accuracy=f"{row.balanced_accuracy:.3f}",
        MCC=f"{row.mcc:.3f}",
    )
    chart(
        px.bar(
            d, x="feature", y=measure, color="model", barmode="group", hover_data=["n"]
        ),
        370,
    )
    table(d.sort_values(measure, ascending=measure == "brier"), "leaderboard")
    opts = {"analysis": design, "model": model, "feature": feature}
    if design != "external":
        table(get("folds", **opts), "folds")
    s = get("scores", **opts)
    if s.empty:
        st.info("No source records for this configuration.")
        return
    fold = st.selectbox("Curves and confusion matrix", ["Pooled", *s.fold.unique()])
    if fold != "Pooled":
        s = s[s.fold == fold]
    st.caption(
        f"{len(s)} saved calls · Top25 ranked the four STS-135 samples perfectly but called both controls flight."
    )
    labels = ["Ground", "Flight"]
    cm = [
        [int(((s.truth == i) & (s.predicted == j)).sum()) for j in range(2)]
        for i in range(2)
    ]
    c = st.columns(3)
    with c[0]:
        chart(
            px.imshow(
                cm,
                x=labels,
                y=labels,
                text_auto=True,
                color_continuous_scale="Teal",
                labels={"x": "Called", "y": "Actual"},
            ).update_layout(coloraxis_showscale=False),
            260,
        )
    if s.truth.nunique() == 2:
        x, y, _ = roc_curve(s.truth, s.score)
        precision, recall, _ = precision_recall_curve(s.truth, s.score)
        with c[1]:
            chart(
                px.line(
                    x=x,
                    y=y,
                    labels={"x": "False positive rate", "y": "True positive rate"},
                ).add_shape(type="line", x0=0, x1=1, y0=0, y1=1, line_dash="dot"),
                260,
            )
        with c[2]:
            chart(
                px.line(
                    x=recall,
                    y=precision,
                    labels={"x": "Recall", "y": "Precision"},
                    line_shape="vh",
                ),
                260,
            )


def explain():
    header(
        "05 / Models",
        "SpaceBio Explain",
        "280 verified explanations · 70 specimens · four frozen model families",
    )
    warn()
    a, _sid = case()
    d = get("explanations", prediction_id=a.prediction_id).sort_values(
        "shap", key=abs, ascending=False
    )
    names = pathway_names()
    genes = get("model_genes")
    mapping = {**names, **dict(zip(genes.gene_id, genes.symbol, strict=True))}
    d["label"] = d.term.map(mapping).fillna(d.term)
    metrics(
        Intercept=f"{a.intercept:.4f}",
        Baseline=f"{a.base:.4f}",
        Reconstructed=f"{a.base + d.shap.sum():.4f}",
        Logit=f"{a.score:.4f}",
    )
    st.caption(
        "Training mean logit + signed SHAP values = decision score. Positive shifts favor flight. Probability is the sigmoid of the total."
    )
    take = d.head(10)
    short = [s[:26] for s in take.label]
    extra = len(d) > 10
    vals = [a.base, *take.shap, *([d.shap.iloc[10:].sum()] if extra else []), 0]
    fig = go.Figure(
        go.Waterfall(
            orientation="h",
            y=["Baseline", *short, *(["Other terms"] if extra else []), "Decision"],
            x=vals,
            measure=["absolute"] + ["relative"] * (len(vals) - 2) + ["total"],
            increasing_marker_color=C,
            decreasing_marker_color=V,
            totals_marker_color=A,
        )
    )
    chart(fig.update_yaxes(autorange="reversed"), 490)
    table(d, "attributions")
    st.download_button(
        "Download explanation JSON",
        json.dumps(
            {
                "warning": get("models", feature=a.feature).warning.iloc[0],
                "prediction": a.to_dict(),
                "terms": d.to_dict("records"),
            },
            indent=2,
            default=str,
        ),
        "explanation.json",
        "application/json",
    )
    st.subheader("Importance across held-out sources")
    g = get("by_arm", feature=a.feature)
    g["weight"] = g.n * g.mean_abs
    imp = g.groupby("term").weight.sum() / g.groupby("term").n.sum()
    imp = imp.nlargest(15).sort_values()
    chart(
        px.bar(
            x=imp,
            y=[mapping.get(k, k) for k in imp.index],
            orientation="h",
            labels={"x": "Mean absolute SHAP", "y": ""},
        ),
        400,
    )
    st.caption(
        "Each held-out source counts once per model. Features excluded from a fold are absent from its mean. Different folds have different references."
    )
    st.subheader("RR-6 and STS-135 · what changed?")
    st.write(
        "Negative coefficients multiplied unusually low RR-6 ground values. Vitamins and cofactors (+1.42), amino acids (+1.39), nucleotides (+0.93) and carbohydrates (+0.81) accounted for about 73% of the mean control displacement."
    )
    st.write(
        "On STS-135, energy integration and nitric oxide contributed about 1.10 of the 1.29 mean logit gap. This retrospective observation rests on two specimens per arm."
    )
    g = get("by_arm", feature=PRIMARY)
    u = g.pivot(index="term", columns=["mission", "truth"], values="mean")
    chart(
        px.imshow(
            (u.xs(1, axis=1, level=1) - u.xs(0, axis=1, level=1)).rename(index=names),
            color_continuous_scale="Tealrose",
            color_continuous_midpoint=0,
            text_auto=".2f",
            labels={"color": "Flight − ground"},
        ),
        455,
    )
    if a.feature == "panels":
        st.caption("Panel membership is fixed across folds.")
    else:
        table(get("stability", feature=a.feature), "feature stability")


def reliability():
    header(
        "08 / Evidence",
        "Model reliability",
        "A stable prediction can be systematically wrong. No tested abstention mechanism has been validated.",
    )
    warn()
    st.subheader("RR-6 · all 19 controls called flight")
    st.write(
        "Both groups shifted above the decision boundary. At confidence ≥0.75, 37 of 39 calls remained, including all 19 errors. Displacement missed six errors and flagged eleven correct calls. Handling, platform and physiology remain confounded."
    )
    mission = select(
        sorted(get("predictions").mission.unique()), "Review mission", "RR-6"
    )
    p = get("predictions", mission=mission, feature=PRIMARY)
    p["confidence"] = p.probability.where(p.probability >= 0.5, 1 - p.probability)
    p["result"] = (p.predicted == p.truth).map({True: "Correct", False: "Error"})
    c = st.columns(2)
    with c[0]:
        st.subheader("Flight calibration")
        b = get("calibration", mission=mission)
        chart(
            px.scatter(
                b,
                x="mean_p",
                y="observed",
                size="n",
                range_x=[0, 1],
                range_y=[-0.06, 1.06],
                hover_data=["n"],
            ).add_shape(type="line", x0=0, x1=1, y0=0, y1=1, line_dash="dot"),
            275,
        )
    with c[1]:
        st.subheader("Risk and retained fraction")
        chart(
            px.line(
                get("risk", mission=mission),
                x="coverage",
                y="risk",
                markers=True,
                hover_data=["floor", "accepted"],
                range_x=[-0.03, 1.03],
                range_y=[-0.04, 1.05],
            ),
            275,
        )
    st.caption(
        "Fixed probability bins and confidence floors. Risk is undefined when no source is accepted. Small cohorts cannot establish calibration."
    )
    chart(
        px.histogram(
            p,
            x="confidence",
            color="result",
            nbins=12,
            range_x=[0.49, 1.01],
            color_discrete_map={"Correct": C, "Error": A},
        ),
        250,
    )
    shift = get("distances", method="displacement")
    chart(
        px.box(
            shift,
            x="mission",
            y="distance",
            points="all",
            hover_data=["cut", "flag", "sample_id"],
            labels={"distance": "Pathway displacement"},
        )
    )
    table(get("alarms", mission=mission), "shift alarms")
    st.subheader("Source deletion · development only")
    chart(
        px.box(
            get("deletion"),
            x="mission",
            y="mean_change",
            color="feature",
            hover_data=["removed", "switches"],
        ),
        310,
    )
    st.caption(
        "342 dependent deletion fits. Prediction changes describe sensitivity to training sources."
    )
    family = st.selectbox("Model card", LABELS, format_func=LABELS.get)
    st.markdown(get("models", feature=family).card.iloc[0])
