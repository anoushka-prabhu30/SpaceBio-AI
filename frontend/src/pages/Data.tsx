import { useState } from "react";
import { Link, useLocation, useSearchParams } from "react-router-dom";
import { useRows, unique, models, type Row } from "../api/client";
import { Pick, Table, Head, Finder } from "../components/controls";
import Plot from "../components/Plot";
const joins = (d: Row[], k: string) =>
  unique(
    d.filter((r) => r[k] != null),
    k,
  ).join(", ");
function Datasets() {
  const [q] = useSearchParams(),
    [f, set] = useState<Record<string, string>>({
      accession: q.get("accession") || "All",
    });
  const s = useRows("/samples"),
    datasets = useRows("/datasets");
  const d = s.filter((r) =>
    Object.entries(f).every(([k, v]) => v === "All" || String(r[k]) === v),
  );
  const counts = unique(d, "accession").map((k) => {
    const g = d.filter((r) => r.accession === k);
    return {
      accession: k,
      samples: g.length,
      sources: unique(g, "animal_id").length,
      flight: g.filter((r) => r.condition === "Space Flight").length,
      ground: g.filter((r) => r.condition === "Ground Control").length,
    };
  });
  return (
    <>
      <Head title="Datasets">
        Eight NASA studies. RR-8 includes the same eight animals across three
        tissues. Compare <Link to="/missions">mission designs</Link> before
        interpreting group differences.
      </Head>
      <div className="filters">
        {[
          "accession",
          "mission_id",
          "tissue",
          "modality",
          "condition",
          "role",
          "sensitivity",
        ].map((k) => (
          <Pick
            key={k}
            label={
              k === "mission_id" ? "Mission" : k[0].toUpperCase() + k.slice(1)
            }
            value={f[k] || "All"}
            options={["All", ...unique(s, k)]}
            onChange={(v) => set({ ...f, [k]: v })}
          />
        ))}
        <button onClick={() => set({})}>Clear</button>
      </div>
      <Plot
        title="Specimens by study"
        layout={{ barmode: "stack" }}
        data={unique(d, "condition").map((k) => ({
          type: "histogram",
          name: k,
          x: d.filter((r) => r.condition === k).map((r) => r.accession),
        }))}
      />
      <Table rows={counts} title="Filtered sources" />
      {datasets
        .filter((r) => counts.some((c) => c.accession === r.accession))
        .map((r) => (
          <details key={String(r.accession)}>
            <summary>
              {r.accession} · {r.mission_id} · {r.tissue}
            </summary>
            <p>{r.title}</p>
            <a href={String(r.source)}>NASA data record ↗</a>
          </details>
        ))}
      <Table rows={d} title="Sample metadata" />
      <details>
        <summary>Original study totals</summary>
        <Table title="Unfiltered study inventory" rows={datasets} />
      </details>
    </>
  );
}
const info: Record<string, string[]> = {
  "RR-1": [
    "21–22 days",
    "Rodent habitat",
    "Flight dissection on orbit, Mini Cold Bag.",
  ],
  "RR-3": [
    "39–41 days",
    "Rodent habitat",
    "Frozen carcass, liquid nitrogen. Sham IgG in both arms.",
  ],
  "RR-6": [
    "~30 or ~60 days",
    "Matched ground",
    "Live return or frozen terminal carcass. Six instrument strings unresolved.",
  ],
  "RR-9": [
    "~33 days",
    "Rodent habitat",
    "Stress only. Live return and immediate dissection. Collection year separates arms.",
  ],
  "STS-135": [
    "13 days",
    "AEM",
    "July 8–21, 2011. Liver frozen 3–4 h after landing. Only two animals per arm.",
  ],
  "RR-8": [
    "Unverified here",
    "Habitat control",
    "Single-cell atlas. Tissue and processing pool are associated.",
  ],
};
function Missions() {
  const [q] = useSearchParams(),
    [which, set] = useState([
      ...new Set([q.get("mission") || "RR-1", "RR-6", "STS-135"]),
    ]);
  const s = useRows("/samples"),
    contrasts = useRows("/contrasts", { stage: "liver" }),
    folds = useRows("/folds", { feature: "pathway_balanced", model: "l2" }),
    ext = useRows("/metrics", {
      analysis: "external",
      feature: "pathway_balanced",
    });
  const rows = which.map((k) => {
    const g = s.filter((r) => r.mission_id === k && r.role !== "Excluded");
    const b =
      k === "STS-135"
        ? ext[0]
        : folds.find(
            (r) =>
              r.fold === "mission_" + k ||
              (k === "RR-9" && r.analysis === "stress"),
          );
    return {
      mission: k,
      role: g[0]?.role,
      duration: info[k]?.[0],
      tissue: joins(g, "tissue"),
      sources: unique(g, "animal_id").length,
      condition: joins(g, "condition"),
      ground_control: info[k]?.[1],
      strain: joins(g, "strain"),
      sex: joins(g, "sex"),
      age: joins(g, "age"),
      platform: joins(g, "instrument") || joins(g, "modality"),
      collection: info[k]?.[2],
      AUROC: b?.auroc,
      balanced_accuracy: b?.balanced_accuracy,
      source: g[0]?.source,
    };
  });
  return (
    <>
      <Head title="Mission comparison">
        Compare eligible cohorts. Collection schedules, assay platforms and
        mouse strains vary. RR-9 is a confounded stress test.
      </Head>
      <div className="chips">
        {Object.keys(info).map((k) => (
          <button
            key={k}
            aria-pressed={which.includes(k)}
            onClick={() =>
              set(
                which.includes(k)
                  ? which.filter((i) => i !== k)
                  : [...which, k],
              )
            }
          >
            {k}
          </button>
        ))}
      </div>
      {which.length < 2 ? (
        <p>Select at least two missions.</p>
      ) : (
        <>
          <Table
            title="Study design and pathway classifier"
            limit={16}
            rows={Object.keys(rows[0])
              .slice(1)
              .map((k) => ({
                field: k.replaceAll("_", " "),
                ...Object.fromEntries(
                  rows.map((r) => [r.mission, r[k as keyof typeof r]]),
                ),
              }))}
          />
          <Plot
            title="Mission duration · days"
            meta="Recorded ranges show the longest cohort duration. RR-6 has separate return and terminal groups. Absolute dates are incomplete."
            data={[
              {
                type: "bar",
                x: which,
                y: which.map(
                  (m) =>
                    ({
                      "RR-1": 22,
                      "RR-3": 41,
                      "RR-6": 60,
                      "RR-9": 33,
                      "STS-135": 13,
                    })[m] ?? null,
                ),
              },
            ]}
          />
          <Table
            title="Available liver differences · flight minus ground"
            rows={contrasts.filter((r) => which.includes(String(r.tissue)))}
          />
        </>
      )}
    </>
  );
}
function Genes() {
  const [q] = useSearchParams(),
    [ids, set] = useState([q.get("id") || "ENSMUSG00000024164"]);
  const a = useRows("/annotations"),
    m = useRows("/model_genes"),
    f = useRows("/frequency"),
    markers = useRows("/atlas/genes"),
    qc = useRows("/qc");
  const genes = ids.map(
    (id) =>
      m.find((r) => r.gene_id === id) ??
      a.find((r) => r.gene_id === id) ?? {
        gene_id: id,
        symbol: id,
        description: null,
      },
  );
  const [all, put] = useState<Record<string, Row[]>>({});
  const values = ids.flatMap((id) => all[id] ?? []);
  return (
    <>
      <Head title="Gene Explorer">
        Compare up to four mouse genes. Animal summaries use log1p counts per
        million. Only 23 markers have individual barcode counts.
      </Head>
      <Finder
        pick={(h) => {
          const id = h.detail.split(" ")[0];
          set([...new Set([...ids, id])].slice(-4));
        }}
      />
      <div className="chips">
        {genes.map((g) => (
          <button
            key={String(g.gene_id)}
            onClick={() => set(ids.filter((i) => i !== g.gene_id))}
          >
            {all[String(g.gene_id)]?.[0]?.symbol || g.symbol} ×
          </button>
        ))}
      </div>
      {ids.map((id, i) => (
        <Gene
          key={id}
          id={id}
          g={genes[i]}
          a={a}
          frequency={f.find((r) => r.term === id)}
          markers={markers}
          qc={qc}
          put={put}
        />
      ))}
      {values.length > 0 && (
        <>
          <Plot
            title="Flight and ground by tissue"
            layout={{
              boxmode: "group",
              yaxis: { title: { text: "log1p CPM" } },
            }}
            data={unique(values, "symbol").map((k) => {
              const v = values.filter((r) => r.symbol === k);
              return {
                name: k,
                type: "box",
                boxpoints: "all",
                x: v.map(
                  (r) =>
                    r.tissue +
                    " · " +
                    (r.condition === "Space Flight" ? "Flight" : "Ground"),
                ),
                y: v.map((r) => r.expression),
              };
            })}
          />
          <Plot
            title="Animal profiles · log1p CPM"
            data={[
              {
                type: "heatmap",
                colorscale: "Blues",
                x: values.map((r) => r.sample_id),
                y: values.map((r) => r.symbol),
                z: values.map((r) => r.expression),
              },
            ]}
          />
          <Table rows={values} title="Gene comparison" />
        </>
      )}
      <Table
        title="Pathway memberships"
        rows={a.filter((r) => ids.includes(String(r.gene_id)))}
        cols={["symbol", "name", "gene_id", "protein"]}
      />
      <GeneEffects ids={ids} />
    </>
  );
}
import { useEffect, type Dispatch, type SetStateAction } from "react";
import { useSearch } from "../api/client";
function Gene({
  id,
  g,
  a,
  markers,
  frequency,
  qc,
  put,
}: {
  id: string;
  g: Row;
  a: Row[];
  markers: Row[];
  frequency?: Row;
  qc: Row[];
  put: Dispatch<SetStateAction<Record<string, Row[]>>>;
}) {
  const found = useSearch(id, "Gene");
  const symbol = found.data?.records[0]?.title ?? String(g.symbol);
  const pb = useRows("/atlas/expression", { id })[0];
  const active = markers.some((m) => m.symbol === symbol);
  useEffect(() => {
    if (!pb || !qc.length) return;
    put((prev) => ({
      ...prev,
      [id]: qc.map((r) => ({
        symbol: pb.symbol,
        gene_id: id,
        tissue: r.tissue,
        condition: r.condition,
        animal: r.animal_id,
        sample_id: r.sample_id,
        expression: pb[String(r.sample_id)],
      })),
    }));
  }, [pb, qc, id, put]);
  return (
    <article className="gene">
      <h2>{symbol}</h2>
      <a href={"https://www.ensembl.org/Mus_musculus/Gene/Summary?g=" + id}>
        {id} ↗
      </a>
      <p>
        {g.description ||
          "No functional description in the selected-gene snapshot."}
      </p>
      <p>
        {a
          .filter((r) => r.gene_id === id)
          .map((r) => r.name)
          .join(" · ") || "No membership in the 14-set library."}{" "}
        {frequency && <>Selected in {frequency.selections} fitted lists.</>}
      </p>
      {active ? (
        <Link to={"/atlas?gene=" + symbol}>Inspect barcode expression ↗</Link>
      ) : (
        <small>Per-cell counts unavailable.</small>
      )}{" "}
      {!pb && (
        <small>
          {" "}
          No pseudobulk values in this catalog. Missing values are not zero.
        </small>
      )}
    </article>
  );
}
function GeneEffects({ ids }: { ids: string[] }) {
  const effects = useRows("/gene_importance");
  const d = effects.filter((r) => ids.includes(String(r.term)));
  return (
    <Table
      title="Mean absolute SHAP · log odds"
      rows={d.map((r) => ({ ...r, feature: models[String(r.feature)] }))}
    />
  );
}
export default function Data() {
  const loc = useLocation();
  return loc.pathname === "/datasets" ? (
    <Datasets />
  ) : loc.pathname === "/missions" ? (
    <Missions />
  ) : (
    <Genes />
  );
}
