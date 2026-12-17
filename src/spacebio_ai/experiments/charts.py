"""Exploratory plots from out-of-fold scores only."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from .tracker import FIG, TABLE

COLORS = ["#136f76", "#c2512e", "#6749a3", "#b59119", "#336595", "#546530"]
CAP = "57 source proxies • RR-1 n=6, RR-3 n=12, RR-6 n=39 • Three missions only"


def canvas(title, caption=CAP, n=1, size=(9, 5)):
    fig, ax = plt.subplots(1, n, figsize=size, layout="constrained", squeeze=False)
    fig.suptitle(title, fontsize=15, weight="bold", color="#18314e")
    fig.supxlabel(caption, fontsize=9, color="#3d5260")
    return fig, ax.ravel()


def save(fig, name):
    fig.savefig(FIG / (name + ".png"), dpi=175, bbox_inches="tight")
    plt.close(fig)


def heat(data, title, name, caption=CAP):
    fig, axes = canvas(title, caption, size=(9, max(4, 0.32 * len(data) + 1.8)))
    ax = axes[0]
    img = ax.imshow(data, aspect="auto", cmap="RdBu", vmin=0, vmax=1)
    for (i, j), v in np.ndenumerate(data.to_numpy()):
        ax.text(
            j,
            i,
            f"{v:.2f}",
            ha="center",
            va="center",
            fontsize=9,
            color="white" if abs(v - 0.5) > 0.32 else "#122034",
        )
    ax.set_xticks(range(len(data.columns)), data.columns)
    ax.set_yticks(range(len(data)), data.index)
    fig.colorbar(img, ax=ax, shrink=0.8)
    save(fig, name)


def render(pred, folds, board, st):
    plt.rcParams.update(
        {
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.prop_cycle": matplotlib.cycler(color=COLORS),
        }
    )
    primary = board.query("analysis=='primary' and average=='macro'")
    ref = "(feature=='top25' or model=='prior')"
    base = primary.query(ref).set_index("model")
    fig, axes = canvas("Training-selected 25 genes • equal mission weights")
    base[["auroc", "ap", "balanced_accuracy", "mcc"]].plot.bar(ax=axes[0], rot=0)
    axes[0].legend(ncol=4, fontsize=8, loc="upper center")
    axes[0].set_ylim(-0.5, 1)
    save(fig, "01_comparison")
    allfold = folds.query("analysis=='primary'").copy()
    allfold["pair"] = allfold.feature + " / " + allfold.model
    for i, k in enumerate(["auroc", "balanced_accuracy"], 2):
        heat(
            allfold.pivot(index="pair", columns="fold", values=k),
            k.replace("_", " ").upper() + " by held-out mission",
            f"0{i}_{k}",
        )
    data = pred.query("analysis=='primary' and " + ref)
    curves = []
    for i, roc in [(4, True), (5, False)]:
        fig, axes = canvas(
            ("ROC" if roc else "Precision–recall") + " • 25 genes and prior",
            n=3,
            size=(13, 4.7),
        )
        for ax, (mission, d) in zip(axes, data.groupby("mission"), strict=True):
            for model, z in d.groupby("model"):
                if roc:
                    x, y, _ = roc_curve(z.truth, z.score)
                else:
                    y, x, _ = precision_recall_curve(z.truth, z.score)
                curves.extend(
                    (i, mission, model, u, v) for u, v in zip(x, y, strict=True)
                )
                ax.plot(x, y, label=model, drawstyle="default" if roc else "steps-post")
            if roc:
                ax.plot([0, 1], [0, 1], "--", color="grey")
            else:
                ax.axhline(d.truth.mean(), ls="--", color="grey")
            ax.set(
                xlabel="False positive rate" if roc else "Recall",
                ylabel="Recall" if roc else "Precision",
                title=mission,
            )
        axes[-1].legend(fontsize=8)
        save(fig, f"0{i}_curves")
    pd.DataFrame(curves, columns=["figure", "mission", "model", "x", "y"]).to_csv(
        TABLE / "curves.csv", index=False
    )
    fig, axes = canvas("25-gene L2 • rows true, columns predicted", n=3, size=(10, 4))
    for ax, (_, r) in zip(
        axes, allfold.query("feature=='top25' and model=='l2'").iterrows(), strict=True
    ):
        mat = np.array([[r.tn, r.fp], [r.fn, r.tp]], dtype=int)
        ax.imshow(mat, cmap="Blues", vmin=0, vmax=24)
        for (i, j), v in np.ndenumerate(mat):
            ax.text(j, i, str(v), ha="center", color="white" if v >= 14 else "black")
        ax.set_title(r.fold)
        ax.set_xticks([0, 1], ["Ground", "Flight"])
        ax.set_yticks([0, 1], ["Ground", "Flight"])
    save(fig, "06_confusion")
    heat(
        primary.query("model!='prior'").pivot(
            index="feature", columns="model", values="auroc"
        ),
        "Macro AUROC • prior = 0.50",
        "07_features",
    )
    fig, axes = canvas(
        "Instrument sensitivity • macro AUROC",
        "57 vs 51 proxies • Same model settings • Diagonal indicates equality",
    )
    for model, d in board.query(
        "average=='macro' and analysis in ['primary','sensitivity']"
    ).groupby("model"):
        z = d.pivot(index="feature", columns="analysis", values="auroc")
        axes[0].scatter(z.primary, z.sensitivity, label=model)
    axes[0].plot([0, 1], [0, 1], "--", color="grey")
    axes[0].legend()
    axes[0].set(xlabel="Primary", ylabel="Sensitivity")
    save(fig, "08_sensitivity")
    heat(
        board.query("analysis=='stress' and average=='macro' and model!='prior'").pivot(
            index="feature", columns="model", values="auroc"
        ),
        "RR-9 stress AUROC • prior = 0.50",
        "09_stress",
        "9 proxies • Collection year separates classes • Confounded stress test",
    )
    fig, axes = canvas(
        "L2 top sets • pairwise Jaccard similarity",
        "Three fold pairs per group • 57 vs 51 sources • At most 250 largest absolute coefficients",
    )
    z = st[st.a == st.b].groupby(["feature", "a"]).jaccard.mean().unstack()
    z.plot.bar(ax=axes[0], rot=20)
    axes[0].set_ylim(0, 1.2)
    save(fig, "10_stability")
    fig, axes = canvas("25-gene L2 • individual flight scores")
    for i, (m, d) in enumerate(data.query("model=='l2'").groupby("mission")):
        for label, s in d.groupby("truth"):
            axes[0].scatter(
                s.score,
                np.full(len(s), i + label * 0.14),
                alpha=0.7,
                color=COLORS[label],
                label=["Ground", "Flight"][label] if i == 0 else None,
            )
    axes[0].set_yticks([0, 1, 2], sorted(data.mission.unique()))
    axes[0].axvline(0.5, color="grey", ls="--")
    axes[0].legend()
    axes[0].set_xlabel("Uncalibrated probability")
    save(fig, "11_confidence")
    fig, axes = canvas(
        "Blocked training-label permutations",
        "49 repeats on 57 proxies • Diagnostic only • Evaluation labels unchanged",
    )
    ax = axes[0]
    ax.hist(
        pd.read_csv(TABLE / "permutations.csv").groupby("repeat").auroc.mean(),
        bins=10,
        alpha=0.65,
    )
    for _, r in pd.concat(
        [
            primary.query("model=='l2' and feature=='top25'"),
            board.query("analysis=='controls' and average=='macro'"),
        ]
    ).iterrows():
        ax.axvline(r.auroc, label=r.feature, color=COLORS[len(ax.lines) + 1])
    ax.legend()
    ax.set(xlabel="Macro AUROC", ylabel="Repeats")
    save(fig, "12_controls")
    fig, axes = canvas(
        "CPU time by estimator • nine representations",
        "57 sources • Three outer fits per representation • Excludes shared preprocessing",
        2,
        (12, 5),
    )
    for ax, col in zip(axes, ["model_fit_s", "inference_s"], strict=True):
        allfold.groupby("model")[col].mean().plot.bar(ax=ax, rot=15, logy=True)
        ax.set_ylabel("Mean seconds • " + col)
    save(fig, "13_resources")
    fig, axes = canvas(
        "25-gene L2 • descriptive calibration",
        "57 cross-fitted scores • Four fixed bins • Labels give source counts, no calibration fitted",
    )
    z = data.query("model=='l2'").copy()
    z["bin"] = pd.cut(z.score, np.linspace(0, 1, 5), include_lowest=True)
    cal = z.groupby("bin", observed=True).agg(
        n=("truth", "size"), mean_score=("score", "mean"), fraction=("truth", "mean")
    )
    cal.to_csv(TABLE / "calibration.csv")
    ax = axes[0]
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.scatter(cal.mean_score, cal.fraction, s=55)
    for r in cal.itertuples():
        ax.annotate(f" n={r.n}", (r.mean_score, r.fraction))
    ax.set(xlabel="Mean score", ylabel="Flight fraction", xlim=(0, 1), ylim=(0, 1))
    save(fig, "14_calibration")
