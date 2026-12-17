"""Descriptive figures. No estimator or learned parameter leaves this module."""

from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from spacebio_ai.features import panels
from spacebio_ai.preprocessing import out, tables

colors = [
    "#006b77",
    "#d35329",
    "#7456b4",
    "#b28a19",
    "#5986b0",
    "#567637",
    "#91577d",
    "#454f63",
]
figdir = Path("reports/figures")


def canvas(title: str, n: int = 2, rows: int = 1):
    fig, axes = plt.subplots(
        rows,
        n,
        figsize=(max(7, 5.8 * n), 4.3 * rows + 0.6),
        layout="constrained",
        squeeze=False,
    )
    fig.suptitle(title, fontsize=15, fontweight="bold", color="#152944")
    return fig, axes.ravel()


def save(fig, name: str) -> None:
    fig.savefig(figdir / f"{name}.png", dpi=180, facecolor="white")
    plt.close(fig)


def scatter(ax, d, x, y, key, title):
    for i, (label, group) in enumerate(d.groupby(key, observed=True)):
        ax.scatter(
            group[x],
            group[y],
            color=colors[i % 8],
            s=3 if len(d) > 200 else 37,
            alpha=0.52 if len(d) > 200 else 0.85,
            label=label,
            linewidth=0,
        )
    ax.set(xlabel=x, ylabel=y, title=title)
    ax.legend(frameon=False, fontsize=8, markerscale=2 if len(d) > 200 else 1)


def heat(ax, d, title, low=0, high=1, cmap="Blues"):
    img = ax.imshow(
        d, aspect="auto", vmin=low, vmax=high, cmap=cmap, interpolation="nearest"
    )
    ax.set_xticks(range(len(d.columns)), d.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(d)), d.index, fontsize=8)
    ax.set_title(title)
    ax.figure.colorbar(img, ax=ax, shrink=0.68)


def bars(ax, d, title):
    d.plot.bar(ax=ax, color=colors[: len(d.columns)], rot=18, width=0.82)
    ax.set(title=title, xlabel="")
    ax.legend(
        frameon=False,
        fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=3,
    )


def run() -> None:
    plt.rcParams.update(
        {
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.titleweight": "bold",
            "axes.titlesize": 11,
            "axes.labelcolor": "#23405a",
            "axes.prop_cycle": matplotlib.cycler(color=colors),
        }
    )
    m = pd.read_csv("reports/sample_eligibility.csv", index_col=0)
    q = pd.read_csv("reports/qc_summary.csv", index_col=0)
    g = pd.read_csv("reports/gene_mapping.csv", index_col=0)
    fig, ax = canvas("01   /   Study composition and eligibility", 2, 2)
    comp = duckdb.sql(
        "select project, condition, count(distinct subject) as n from m group by all order by 1,2"
    ).df()
    comp.to_csv(tables / "composition.csv", index=False)
    bars(
        ax[0],
        comp.pivot(index="project", columns="condition", values="n").fillna(0),
        "Liver • distinct sources by arm",
    )
    bars(
        ax[1],
        q.groupby(["tissue", "condition"]).animal_id.nunique().unstack(),
        "Atlas • same eight mice across tissues",
    )
    bars(
        ax[2],
        pd.crosstab(m.project, m.eligible).rename(
            columns={False: "Outside primary", True: "Primary"}
        ),
        "Liver • source eligibility",
    )
    fields = [
        "age",
        "sex",
        "strain",
        "technical_batch",
        "days",
        "habitat",
        "dissection",
        "location",
        "instrument",
        "preservation",
    ]
    missing = m[fields].isna().groupby(m.project).mean()
    missing.to_csv(tables / "missing.csv")
    heat(ax[3], missing, "Missing metadata • fraction")
    save(fig, "01_design")
    cells = pd.read_parquet(out / "cell_qc.parquet")
    fig, ax = canvas("02   /   Barcode quality before filtering", 2, 2)
    for a, key in zip(ax, ["counts", "genes", "mt", "ribo"], strict=True):
        for i, (t, d) in enumerate(cells.groupby("tissue")):
            values = np.sort(d[key].to_numpy())
            a.plot(values, np.arange(1, len(d) + 1) / len(d), color=colors[i], label=t)
        a.set(
            xlabel={
                "counts": "Total counts",
                "genes": "Detected genes",
                "mt": "Mitochondrial counts (%)",
                "ribo": "Ribosomal counts (%)",
            }[key],
            ylabel="Cumulative fraction",
        )
        if key in {"counts", "genes"}:
            a.set_xscale("log")
        a.legend(frameon=False, fontsize=8)
    save(fig, "02_qc")
    fig, ax = canvas("03   /   Retention by specimen and condition")
    q[["after"]].assign(removed=q.before - q.after).plot.barh(
        stacked=True, ax=ax[0], color=colors[:2], fontsize=7
    )
    ax[0].set(xlabel="Barcodes", ylabel="")
    bars(
        ax[1],
        q.groupby(["tissue", "condition"]).after.sum().unstack(),
        "Retained barcodes • unequal recovery",
    )
    save(fig, "03_retention")
    for i, key in enumerate(["combined", "OSD-918", "OSD-922", "OSD-924"], 4):
        d = pd.read_parquet(tables / f"embedding_{key}.parquet")
        title = "Combined atlas" if key == "combined" else d.tissue.iloc[0].capitalize()
        fig, ax = canvas(
            f"{i:02}   /   {title}   •   {len(d):,} retained barcodes", 2, 2
        )
        for a, k in zip(
            ax,
            [
                "tissue" if i == 4 else "animal_id",
                "condition",
                "technical_batch" if i == 4 else "condition",
                "cluster",
            ],
            strict=True,
        ):
            x, y = ("PC1", "PC2") if a in ax[:2] else ("UMAP1", "UMAP2")
            scatter(a, d, x, y, k, k.replace("_", " ").title())
        save(fig, f"{i:02}_{key}")
    for i, (name, meta, col) in enumerate(
        [("pseudobulk", q, "tissue"), ("liver", m, "project")], 8
    ):
        raw = pd.read_parquet(out / f"{name}.parquet")
        meta = meta.loc[raw.columns]
        log = np.log1p(raw.div(raw.sum()) * 1e6)
        pca = PCA(n_components=2, svd_solver="full")
        pcs = pca.fit_transform(log.T)
        coords = meta.copy()
        coords[["PC1", "PC2"]] = pcs
        coords.to_csv(tables / f"pca_{name}.csv")
        ev = pca.explained_variance_ratio_ * 100
        fig, ax = canvas(
            f"{i:02}   /   {name.title()}   •   PC1 {ev[0]:.1f}%   /   PC2 {ev[1]:.1f}%",
            2,
            2,
        )
        scatter(ax[0], coords, "PC1", "PC2", col, "Sample structure")
        scatter(ax[1], coords, "PC1", "PC2", "condition", "Exposure and controls")
        scatter(
            ax[2],
            coords,
            "PC1",
            "PC2",
            "technical_batch" if i == 8 else "instrument",
            "Pool" if i == 8 else "Instrument as recorded",
        )
        dist = []
        for label, group in meta.groupby(col):
            vals = log[group.index].to_numpy().ravel()
            hist, edges = np.histogram(vals, bins=np.linspace(0, 14, 71))
            ax[3].plot(edges[:-1], hist / len(vals), label=label)
            dist.extend(
                (label, x, h / len(vals)) for x, h in zip(edges[:-1], hist, strict=True)
            )
        ax[3].set(
            yscale="log",
            xlabel="log(1 + CPM)",
            ylabel="Fraction per bin",
            title="Expression distribution",
        )
        ax[3].legend(frameon=False, fontsize=8)
        pd.DataFrame(dist, columns=["group", "left", "fraction"]).to_csv(
            tables / f"hist_{name}.csv", index=False
        )
        save(fig, f"{i:02}_{name}")
        sim = log.corr()
        sim.to_csv(tables / f"similarity_{name}.csv")
        order = meta.sort_values([col, "condition"])
        sim = sim.loc[order.index, order.index]
        fig, axes = canvas(f"{i:02}b   /   {name.title()} similarity", 1)
        a = axes[0]
        img = a.imshow(
            sim, cmap="viridis", vmin=sim.min().min(), vmax=1, interpolation="nearest"
        )
        sizes = order.groupby(col).size()
        for setter in (a.set_xticks, a.set_yticks):
            setter(sizes.cumsum() - sizes / 2 - 0.5, sizes.index, fontsize=8)
        for line in sizes.cumsum()[:-1]:
            a.axvline(line - 0.5, color="white", lw=0.7)
            a.axhline(line - 0.5, color="white", lw=0.7)
        fig.colorbar(img, ax=a, label="Pearson r • log(1 + CPM)")
        save(fig, f"{i:02}b_similarity_{name}")
    fig, ax = canvas("10   /   Identifier coverage and study design")
    coverage = g.groupby("namespace")[sorted(m.accession.unique())].sum().T
    coverage.to_csv(tables / "coverage.csv")
    heat(
        ax[0],
        coverage.div(g.namespace.value_counts(), axis=1),
        "Fraction of union present",
    )
    design = m[m.flight_ground]
    heat(
        ax[1],
        pd.crosstab(design.project, design.age_label, normalize="index"),
        "Age at launch • within mission",
    )
    save(fig, "10_confounding")
    sets = panels(g[g.shared])
    pd.DataFrame(
        [(k, g.loc[v, "symbol"], v) for k, ids in sets.items() for v in ids],
        columns=["panel", "symbol", "id"],
    ).to_csv(tables / "panel_members.csv", index=False)
    scores = pd.DataFrame({k: log.loc[ids].mean() for k, ids in sets.items()}).join(
        m[["project", "condition", "eligible"]]
    )
    scores.to_csv(tables / "panel_scores.csv")
    use = scores[scores.eligible]
    means = use.groupby(["project", "condition"])[list(sets)].mean()
    delta = means.xs("Space Flight", level=1) - means.xs("Ground Control", level=1)
    delta.to_csv(tables / "panel_difference.csv")
    fig, ax = canvas("11   /   Liver gene panels   •   descriptive contrasts", 1)
    lim = delta.abs().max().max()
    heat(ax[0], delta, "Flight minus ground • mean log(1 + CPM)", -lim, lim, "RdBu_r")
    save(fig, "11_panels")
