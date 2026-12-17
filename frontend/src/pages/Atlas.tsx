import { useState } from "react";
import { useSearchParams } from "react-router-dom";
import { useRows, unique } from "../api/client";
import { Head, Pick, Table, Export, Hint } from "../components/controls";
import Plot from "../components/Plot";
export default function Atlas() {
  const [params] = useSearchParams();
  const [projection, view] = useState("3D PCA"),
    [color, paint] = useState(params.has("gene") ? "expression" : "tissue"),
    [gene, marker] = useState(params.get("gene") || "C3"),
    [filters, set] = useState<Record<string, string>>({});
  const tissues = useRows("/atlas/tissues");
  const q = useRows("/qc"),
    genes = useRows("/atlas/genes");
  const rows = useRows("/atlas/embedding", filters, { gene });
  const three = projection === "3D PCA";
  const [x, y] = three
    ? ["axis1", "axis2"]
    : projection === "2D PCA"
      ? ["PC1", "PC2"]
      : ["UMAP1", "UMAP2"];
  const animals = unique(rows, "animal_id").length;
  const grouped = color === "expression" ? ["expression"] : unique(rows, color);
  const titles: Record<string, string> = {
    tissue: "Tissue",
    condition: "Condition",
    sample_id: "Sample",
    animal_id: "Animal",
    technical_batch: "Pool",
    expression: "Expression",
  };
  const meta = `RR-8 · OSD-918, 922, 924 · ${unique(rows, "tissue").join(", ")} · ${projection} · ${gene} raw counts · ${
    Object.entries(filters)
      .map(([k, v]) => k + " " + v)
      .join(" / ") || "All samples"
  } · ${rows.length.toLocaleString()} observations · ${animals} animals`;
  const axis = (i: number) => ({
    title: { text: "PC " + i },
    showbackground: false,
    gridcolor: "#dbe4ee",
  });
  const subset = q.filter((r) =>
    Object.entries(filters).every(([k, v]) => r[k] === v),
  );
  const pb = useRows("/atlas/expression", { symbol: gene })[0];
  const enriched = subset.map((r) => ({
    ...r,
    log1p_CPM: pb?.[String(r.sample_id)] ?? null,
  }));
  const paths = useRows("/pathways"),
    [term, choose] = useState("R-MMU-166658");
  const scores = useRows("/profiles", { stage: "atlas", term }).filter((r) =>
    subset.some((s) => s.sample_id === r.sample_id),
  );
  return (
    <>
      <Head title="Genomic Atlas">
        52,996 observations from eight mice. Each point is a retained barcode,
        not an independent animal. Explore <Hint term="PCA" /> or{" "}
        <Hint term="UMAP" /> without assigning cell types.
      </Head>
      <div className="line">
        <div className="tools">
          {["3D PCA", "2D UMAP", "2D PCA"].map((p) => (
            <button
              key={p}
              aria-pressed={p === projection}
              onClick={() => view(p)}
            >
              {p}
            </button>
          ))}
        </div>
        <button onClick={() => set({})}>Clear filters</button>
      </div>
      <div className="filters">
        {["tissue", "condition", "animal_id", "sample_id"].map((k) => (
          <Pick
            key={k}
            label={titles[k]}
            value={filters[k] ?? "All"}
            options={["All", ...unique(q, k)]}
            onChange={(v) => {
              const f = { ...filters };
              if (v === "All") delete f[k];
              else f[k] = v;
              set(f);
            }}
          />
        ))}
        <Pick
          label="Color by"
          names={titles}
          options={Object.keys(titles)}
          value={color}
          onChange={paint}
        />
        <Pick
          label="Marker"
          options={genes.map((r) => String(r.symbol))}
          value={gene}
          onChange={(g) => {
            marker(g);
            paint("expression");
          }}
        />
      </div>
      {rows.length ? (
        <>
          <Plot
            title={
              rows.length.toLocaleString() +
              " observations · " +
              animals +
              " animals"
            }
            meta={meta}
            reset={three}
            height={540}
            layout={
              three
                ? {
                    scene: { xaxis: axis(1), yaxis: axis(2), zaxis: axis(3) },
                    margin: { t: 48, l: 0, r: 0, b: 0 },
                    legend: { orientation: "h", y: 1.09 },
                  }
                : {
                    xaxis: { title: { text: x } },
                    yaxis: { title: { text: y } },
                  }
            }
            data={grouped.map((k) => {
              const g =
                color === "expression"
                  ? rows
                  : rows.filter((r) => r[color] === k);
              return {
                type: three ? "scatter3d" : "scattergl",
                mode: "markers",
                name: k,
                x: g.map((r) => r[x]),
                y: g.map((r) => r[y]),
                ...(three ? { z: g.map((r) => r.axis3) } : {}),
                marker: {
                  size: three ? 3 : 5,
                  opacity: 0.78,
                  ...(color === "expression"
                    ? {
                        color: g.map((r) => r.expression),
                        colorscale: "Viridis",
                        showscale: true,
                        colorbar: { title: { text: gene } },
                      }
                    : {}),
                },
                text: g.map((r) =>
                  [
                    r.observation,
                    r.tissue,
                    r.animal_id,
                    r.sample_id,
                    r.condition,
                    r.technical_batch,
                    gene + " counts " + r.expression,
                  ].join("<br>"),
                ),
                hoverinfo: "text",
              };
            })}
          />
          <p>
            Drag to rotate in 3D. Use the toolbar to pan or zoom and the legend
            to hide groups. Counts and exports cover the filtered sample before
            legend toggles. Up to 5,000 points per view, interleaved across
            specimens.
          </p>
          <div className="tools">
            <Export
              rows={rows.map((r) => ({ ...r, figure_metadata: meta }))}
              name="Coordinates"
            />
            <Export
              rows={rows.map(
                ({
                  observation,
                  tissue,
                  animal_id,
                  sample_id,
                  technical_batch,
                  condition,
                }) => ({
                  observation,
                  tissue,
                  animal_id,
                  sample_id,
                  technical_batch,
                  condition,
                }),
              )}
              name="Observation metadata"
            />
          </div>
          <Plot
            title={gene + " counts by tissue"}
            data={unique(rows, "condition").map((k) => {
              const g = rows.filter((r) => r.condition === k);
              return {
                type: "box",
                name: k,
                x: g.map((r) => r.tissue),
                y: g.map((r) => r.expression),
                boxpoints: false,
              };
            })}
            layout={{
              boxmode: "group",
              yaxis: { title: { text: "Raw counts" } },
            }}
          />
          <Table rows={tissues} title="Tissue retention before and after QC" />
          <Table rows={enriched} title="Sample QC and pseudobulk" />
          <Pick
            label="Animal pathway"
            options={unique(paths, "pathway")}
            value={term}
            onChange={choose}
            names={Object.fromEntries(paths.map((p) => [p.pathway, p.name]))}
          />
          <Table title="Animal scores" rows={scores} />
        </>
      ) : (
        <p className="empty">
          No matching observations. Clear filters or check the selected animal
          and tissue.
        </p>
      )}
    </>
  );
}
