"""Offline Reactome membership, overrepresentation and animal-level summaries."""

from itertools import combinations

import gseapy as gp
import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, hypergeom

from spacebio_ai.evaluation.external import require
from spacebio_ai.features.benchmark import logcounts

from .frozen import T


def annotations():
    g = pd.read_csv("reports/gene_mapping.csv", index_col=0).query("shared")
    g = g[g.symbol.notna() & ~g.symbol.duplicated(keep=False)]
    ref = pd.concat(
        [pd.read_csv(f"configs/{k}98.csv") for k in ["metabolism", "immune"]]
    )
    members = pd.read_csv("reports/tables/phase5/members.csv")
    ref = ref[
        ref.pathway.isin(members.pathway)
        | ref.pathway.isin(["R-MMU-166658", "R-MMU-913531", "R-MMU-168898"])
    ]
    ann = ref.merge(
        g.reset_index()[["gene_id", "symbol", "biotype"]],
        on="symbol",
        validate="many_to_one",
    )
    ann["source"] = "https://reactome.org/content/detail/" + ann.pathway
    ann["protein"] = "https://www.uniprot.org/uniprotkb/" + ann.uniprot
    ann.to_csv(T / "annotations.csv", index=False)
    sets = {k: set(v.gene_id) for k, v in ann.groupby("pathway")}
    for k, d in members.groupby("pathway"):
        require(sets[k] == set(d.id), k)
    require(len(sets) == 14, "Incomplete Reactome snapshot")
    return g, sets, ann


def networks(sets, g):
    graph = nx.Graph()
    overlap = nx.Graph()
    for k, genes in sets.items():
        graph.add_node(k, kind="pathway")
        overlap.add_node(k, size=len(genes))
        for gene in sorted(genes):
            graph.add_node(gene, kind="gene", symbol=g.at[gene, "symbol"])
            graph.add_edge(k, gene)
    for u, v in combinations(sets, 2):
        shared = sets[u] & sets[v]
        if shared:
            overlap.add_edge(
                u,
                v,
                count=len(shared),
                jaccard=len(shared) / len(sets[u] | sets[v]),
                genes=", ".join(sorted(g.loc[list(shared), "symbol"])),
            )
    for name, G in [("membership", graph), ("overlap", overlap)]:
        nx.write_graphml(G, T / f"{name}.graphml")
        nx.to_pandas_edgelist(G).to_csv(T / f"{name}.csv", index=False)
    return overlap


def ora(universe: set, hits: set, sets: dict) -> list:
    require(hits <= universe and len(hits) > 0, "Invalid hits")
    library = {k: sorted(v & universe) for k, v in sets.items()}
    expected = {k: len(hits.intersection(v)) for k, v in library.items()}
    observed = {}
    if any(expected.values()):
        result = gp.enrich(
            gene_list=sorted(hits),
            gene_sets=library,
            background=sorted(universe),
            outdir=None,
            no_plot=True,
            verbose=False,
        ).results
        observed = dict(zip(result.Term, result["P-value"], strict=True))
    rows = []
    for k, v in library.items():
        n = expected[k]
        p = hypergeom.sf(n - 1, len(universe), len(v), len(hits))
        require(n == 0 or k in observed, "Missing GSEApy result")
        np.testing.assert_allclose(observed.get(k, 1), p, rtol=1e-7, atol=1e-14)
        rows.append(
            {
                "term": k,
                "universe": len(universe),
                "size": len(v),
                "list_size": len(hits),
                "hits": n,
                "p": p,
                "genes": "|".join(sorted(hits.intersection(v))),
            }
        )
    return rows


def summarize(z, metadata, sets, stage):
    rows = []
    for tissue, d in metadata.groupby("tissue"):
        require(
            d.animal_id.nunique() == len(d) and d.index.is_unique, "Repeated animal"
        )
        flight = d.condition.eq("Space Flight")
        require(
            set(d.condition) == {"Ground Control", "Space Flight"}
            and min(flight.sum(), (~flight).sum()) >= 2,
            "Arms",
        )
        for k, ids in sets.items():
            common = z.columns.intersection(sorted(ids))
            require(len(common) > 0, k)
            values = z.loc[d.index, common].mean(axis=1)
            for sid, value in values.items():
                rows.append(
                    (
                        stage,
                        tissue,
                        k,
                        len(common),
                        len(ids),
                        sid,
                        d.at[sid, "animal_id"],
                        int(flight[sid]),
                        value,
                    )
                )
    return pd.DataFrame(
        rows,
        columns=[
            "stage",
            "tissue",
            "term",
            "covered",
            "required",
            "sample_id",
            "animal",
            "truth",
            "value",
        ],
    )


def contrast(data):
    rows = []
    for key, d in data.groupby(["stage", "tissue", "term"]):

        def delta(a):
            means = a.groupby("truth").value.mean()
            return means[1] - means[0]

        effects = [delta(d.drop(i)) for i in d.index]
        rows.append((*key, len(d), delta(d), min(effects), max(effects)))
    return pd.DataFrame(
        rows, columns=["stage", "tissue", "term", "n", "delta", "low", "high"]
    )


def biology(x, m):
    g, sets, ann = annotations()
    net = networks(sets, g)
    local = set(
        pd.read_csv("reports/tables/phase4/membership.csv")
        .query("set=='complement'")
        .id
    )
    all_sets = {**sets, "local_complement": local}
    all_sets["complement_without_Ig_prefix"] = {
        i
        for i in sets["R-MMU-166658"]
        if not g.at[i, "symbol"].startswith(("Igh", "Igl", "Igk"))
    }
    meta = m[m.eligible].copy()
    meta["tissue"] = meta.project
    z = pd.DataFrame(logcounts(x.loc[meta.index]), index=meta.index, columns=x.columns)
    profiles = [summarize(z, meta, all_sets, "liver")]
    tests = []
    for mission, d in meta.groupby("project"):
        a = z.loc[d.index, g.index].sort_index(axis=1)
        y = d.condition.eq("Space Flight")
        diff = (a[y].mean() - a[~y].mean())[a.nunique() > 1]
        for direction, sign in [("up", 1), ("down", -1)]:
            ranked = (sign * diff).sort_values(ascending=False, kind="stable")
            hits = set(ranked[ranked > 0].head(250).index)
            require(len(hits) == 250, "Insufficient directional genes")
            tests.extend(
                {"mission": mission, "direction": direction, **r}
                for r in ora(set(diff.index), hits, sets)
            )
    table = pd.DataFrame(tests)
    require(len(table) == 84, "Incomplete family")
    table["q_bh"] = false_discovery_control(table.p)
    table.to_csv(T / "enrichment.csv", index=False)
    a = pd.read_csv("reports/tables/pca_pseudobulk.csv", index_col=0)
    require(
        len(a) == 24
        and a.animal_id.nunique() == 8
        and a.groupby("animal_id").condition.nunique().eq(1).all(),
        "Atlas grouping",
    )
    for suffix, stage in [("", "atlas"), ("_before", "before")]:
        counts = pd.read_parquet(f"data/processed/pseudobulk{suffix}.parquet").T
        require(
            counts.index.sort_values().equals(a.index.sort_values()), "Atlas mismatch"
        )
        profiles.append(
            summarize(
                pd.DataFrame(
                    logcounts(counts), index=counts.index, columns=counts.columns
                ),
                a,
                all_sets,
                stage,
            )
        )
    values = pd.concat(profiles, ignore_index=True)
    values.to_csv(T / "profiles.csv", index=False)
    contrasts = contrast(values)
    contrasts.to_csv(T / "contrasts.csv", index=False)
    return net, contrasts, ann
