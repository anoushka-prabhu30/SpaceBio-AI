import { useState } from "react";
import { useLocation, useSearchParams, Link } from "react-router-dom";
import { useRows, unique } from "../api/client";
import { Pick, Head, Table, Hint } from "../components/controls";
import Plot from "../components/Plot";
export default function Biology() {
  const network = useLocation().pathname === "/networks",
    [params] = useSearchParams();
  const modelGenes = useRows("/model_genes");
  const paths = useRows("/pathways"),
    genes = useRows("/annotations"),
    edges = useRows("/overlap"),
    tests = useRows("/enrichment"),
    effects = useRows("/contrasts");
  const [id, set] = useState(params.get("id") || ""),
    [threshold, T] = useState(1),
    [query, Q] = useState("");
  const names = Object.fromEntries(
      paths.map((r) => [String(r.pathway), String(r.name)]),
    ),
    ids = Object.keys(names);
  const hits = genes.filter((r) =>
    [r.symbol, r.name, r.pathway, r.gene_id].some((s) =>
      String(s).toLowerCase().includes(query.trim().toLowerCase()),
    ),
  );
  const options = query ? unique(hits, "pathway") : ids,
    key = options.includes(id) ? id : options[0];
  const links = edges.filter((e) => Number(e.count) >= threshold),
    near = links.filter((r) => [r.source, r.target].includes(key));
  const x = ids.map((_, i) => Math.sin((i * 2 * Math.PI) / ids.length)),
    y = ids.map((_, i) => Math.cos((i * 2 * Math.PI) / ids.length)),
    axis = { visible: false, range: [-1.23, 1.23] };
  return (
    <>
      <Head title={network ? "Networks" : "Pathways"}>
        {network
          ? "Edges connect Reactome annotations that share genes. Select a numbered pathway to inspect its members. The circular layout carries no biological distance information."
          : "Explore mouse pathway annotations, enrichment and animal-level differences. Shared genes can contribute to multiple terms."}
      </Head>
      <div className="filters">
        <label>
          Find gene or pathway
          <input
            type="search"
            value={query}
            onChange={(e) => Q(e.target.value)}
          />
        </label>
        <Pick
          label="Pathway"
          value={key || ""}
          options={options}
          names={names}
          onChange={set}
        />
        {network && (
          <label>
            Minimum shared genes · {threshold}
            <input
              type="range"
              min={1}
              max={Math.max(1, ...edges.map((e) => Number(e.count)))}
              value={threshold}
              onChange={(e) => T(+e.target.value)}
            />
          </label>
        )}
      </div>
      {!key ? (
        <p>No matching annotations.</p>
      ) : (
        <>
          {network ? (
            <>
              <Plot
                title="Shared annotations"
                height={490}
                meta={
                  ids.indexOf(key) +
                  1 +
                  " · " +
                  names[key] +
                  " · " +
                  near.length +
                  " neighboring pathways"
                }
                layout={{
                  showlegend: false,
                  dragmode: "pan",
                  xaxis: axis,
                  yaxis: { ...axis, scaleanchor: "x" },
                }}
                pick={(v) => {
                  if (ids.includes(v)) {
                    set(v);
                    Q("");
                  }
                }}
                data={[
                  ...links.map((r) => {
                    const i = ids.indexOf(String(r.source)),
                      j = ids.indexOf(String(r.target));
                    return {
                      mode: "lines",
                      x: [x[i], x[j]],
                      y: [y[i], y[j]],
                      line: {
                        color: near.includes(r) ? "#168577" : "#dce5ee",
                        width: 1 + Math.log(Number(r.count)),
                      },
                      hoverinfo: "text",
                      text: r.count + " genes",
                    };
                  }),
                  {
                    mode: "markers+text",
                    x,
                    y,
                    text: ids.map((_, i) => String(i + 1)),
                    customdata: ids,
                    hovertext: ids.map((k) => names[k]),
                    hoverinfo: "text",
                    textfont: { color: "white" },
                    marker: {
                      size: 26,
                      color: ids.map((k) =>
                        key === k ? "#633bc2" : "#1956b6",
                      ),
                    },
                  },
                ]}
              />
              <Table
                title="Shared genes"
                rows={near.map((r) => ({
                  ...r,
                  source: names[String(r.source)],
                  target: names[String(r.target)],
                }))}
              />
            </>
          ) : (
            <>
              <p>
                <Hint term="Pathway enrichment" /> uses directional lists of 250
                genes. Interpret Benjamini–Hochberg adjusted q values alongside
                the universe and hit counts. Immunoglobulin membership can drive
                the complement signal. Atlas tissues share eight animals.
              </p>
              {key === "R-MMU-166658" && (
                <>
                  <p>
                    Thirteen of the 14 RR-1 hits have immunoglobulin prefixes.
                    The remaining hit is Cd19. None belongs to the seven-gene
                    local complement panel. This enrichment alone cannot
                    establish complement activation.
                  </p>
                  <Table
                    title="Complement sensitivity contrasts"
                    rows={effects.filter((r) =>
                      [
                        "local_complement",
                        "complement_without_Ig_prefix",
                      ].includes(String(r.term)),
                    )}
                  />
                </>
              )}
              <Table
                title="Enrichment by mission"
                rows={tests.filter((r) => r.term === key)}
                cols={[
                  "mission",
                  "direction",
                  "hits",
                  "p",
                  "q_bh",
                  "universe",
                  "size",
                  "genes",
                ]}
              />
              <Table
                title="Flight minus ground"
                rows={effects.filter((r) => r.term === key)}
              />
              <details>
                <summary>Frozen gene annotations</summary>
                <Table title="Model genes" rows={modelGenes} />
              </details>
              <details>
                <summary>All contrasts including sensitivity checks</summary>
                <Table rows={effects} title="Recorded contrasts" />
              </details>
              <Link to={"/networks?id=" + key}>Inspect shared genes →</Link>
            </>
          )}
          <h2>{names[key]}</h2>
          <a href={"https://reactome.org/content/detail/" + key}>{key} ↗</a>
          <Table
            title="Matching members"
            rows={hits.filter((r) => r.pathway === key)}
            cols={["symbol", "gene_id", "biotype", "uniprot", "protein"]}
          />
        </>
      )}
    </>
  );
}
