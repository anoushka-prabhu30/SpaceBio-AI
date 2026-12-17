import gfm from "remark-gfm";
import { useState } from "react";
import { Link, useLocation, useSearchParams } from "react-router-dom";
import Markdown from "react-markdown";
import { useRows, unique } from "../api/client";
import { Head, Pick, Table, save } from "../components/controls";
const definitions = {
  "Spaceflight transcriptomics":
    "Study of RNA abundance during or after flight, often compared with ground controls.",
  "RNA sequencing":
    "Reading fragments of RNA through a sequencing library to estimate transcript abundance.",
  "Single-cell RNA sequencing":
    "Measuring RNA in individual cells using barcodes that distinguish captured material.",
  "Gene expression": "Here, the measured abundance of RNA assigned to a gene.",
  Pseudobulk:
    "Counts aggregated across barcodes within a biological sample before comparison.",
  "Biological replicate":
    "An independent experimental unit, such as one mouse.",
  "Technical replicate": "Another measurement of the same biological material.",
  UMAP: "A low-dimensional view emphasizing local neighborhoods. Global distances can be misleading.",
  PCA: "Principal component analysis projects data onto perpendicular axes of decreasing variance.",
  AUROC:
    "Probability that a random flight specimen scores above a ground control, counting ties as half.",
  "Balanced accuracy":
    "Mean of flight sensitivity and ground specificity at a chosen threshold.",
  SHAP: "Contributions measured against a background expectation. These sum with the baseline to the model output on the explained scale.",
  "Model calibration":
    "Agreement between predicted probabilities and observed frequencies.",
  "Distribution shift":
    "Changes in the data distribution between training and evaluation.",
  "Domain generalization":
    "Applying a trained model to an unseen setting such as a different mission.",
  "Feature selection":
    "Choosing inputs using training data or a predefined rule.",
  "Pathway enrichment":
    "Testing whether a gene set is represented more than expected against a specified background.",
  "Multiple-testing correction":
    "Adjusting statistical evidence to account for testing many hypotheses.",
  Confounding:
    "A factor associated with both the exposure and outcome that can distort their relationship.",
  "Data leakage":
    "Information from evaluation examples influencing training or model choice.",
  "Independent replication":
    "Evaluating a prespecified result using separate biological sources.",
};
function Glossary() {
  const [p] = useSearchParams(),
    [q, set] = useState(p.get("q") || "");
  const matches = Object.entries(definitions).filter((pair) =>
    pair.join(" ").toLowerCase().includes(q.toLowerCase()),
  );
  return (
    <>
      <Head title="Glossary">
        A field guide to the study and its measurements.
      </Head>
      <label>
        Search terms and definitions
        <input type="search" value={q} onChange={(e) => set(e.target.value)} />
      </label>
      {matches.length ? (
        matches.map(([k, v]) => (
          <article key={k}>
            <h2>{k}</h2>
            <p>{v}</p>
          </article>
        ))
      ) : (
        <p>No matches.</p>
      )}
    </>
  );
}
function Reports() {
  const docs = useRows("/documents"),
    [slug, set] = useState("phase7_interpretation"),
    d = docs.find((r) => r.slug === slug);
  return (
    <>
      <div className="noPrint">
        <Head title="Research reports">
          Read local editions of the scientific record. Markdown omits linked
          files and figures. Print the interpretation report for the original
          figures. Use the chart controls for separate figure exports.
        </Head>
        <div className="filters">
          <Pick
            label="Report"
            options={unique(docs, "slug")}
            names={Object.fromEntries(docs.map((r) => [r.slug, r.title]))}
            value={slug}
            onChange={set}
          />
          <button
            disabled={!d}
            onClick={() =>
              save(String(d?.content), slug + ".md", "text/markdown")
            }
          >
            Markdown
          </button>
          <button disabled={!d} onClick={() => window.print()}>
            Print or save PDF
          </button>
        </div>
      </div>
      {d && (
        <article className="paper">
          <Markdown remarkPlugins={[gfm]}>{String(d.content)}</Markdown>
          {slug === "phase7_interpretation" &&
            ["contrast", "failure", "replication", "atlas"].map((k, i) => (
              <figure key={k}>
                <img
                  src={"/figures/" + k + ".png"}
                  alt={
                    [
                      "Signed model gaps",
                      "RR-6 classification failure",
                      "STS-135 contributions",
                      "Atlas tissue differences",
                    ][i]
                  }
                />
                <figcaption>
                  Figure {i + 1}.{" "}
                  {
                    [
                      "Signed flight minus ground attribution differences across missions.",
                      "RR-6 logits exceed the classification threshold in both arms.",
                      "STS-135 attributions for four independent sources.",
                      "RR-8 tissue contrasts use eight animals, with shared sources across tissues.",
                    ][i]
                  }{" "}
                  Source · Phase 7 interpretation.
                </figcaption>
              </figure>
            ))}
          <p>
            Research only. Limited cross-mission evidence. Original report{" "}
            {slug}.md · SHA-256 {d.sha256}
          </p>
        </article>
      )}
    </>
  );
}
function Experiments() {
  const rows = useRows("/experiments"),
    reg = useRows("/registry"),
    sources = useRows("/provenance");
  return (
    <>
      <Head title="Experiments">
        Recorded training and analysis runs. Resource use reflects the original
        environment.
      </Head>
      <Table
        title="Experiment log"
        rows={rows}
        cols={["phase", "run_id", "seconds", "peak_mib", "git", "protocol"]}
      />
      {rows.map((r) => (
        <details key={String(r.run_id)}>
          <summary>
            Phase {r.phase} · {r.run_id}
          </summary>
          {["versions", "configuration", "metrics"].map((k) => (
            <pre key={k}>
              {k} {String(r[k])}
            </pre>
          ))}
        </details>
      ))}
      <Table title="Model registry" rows={reg} />
      <Table title="Source checksums" rows={sources} />
    </>
  );
}
export default function Project() {
  const path = useLocation().pathname;
  if (path === "/glossary") return <Glossary />;
  if (path === "/reports") return <Reports />;
  if (path === "/experiments") return <Experiments />;
  return (
    <>
      <Head title="Methodology">
        Two mouse research cohorts address different questions. The atlas and
        the liver classifier have separate units of analysis.
      </Head>
      <h2>Animal-level summaries</h2>
      <p>
        RR-8 contributes 24 tissue libraries from eight animals. Filtered
        barcodes illustrate cellular variation. Summed counts within each animal
        and tissue support pseudobulk comparisons. Tissue differences can
        reflect processing pools.
      </p>
      <h2>Cross-mission prediction</h2>
      <p>
        Each primary evaluation holds out one of RR-1, RR-3 and RR-6.
        Preprocessing and selection use training sources only. RR-9 tests stress
        conditions. Four STS-135 sources provide a small external check. All 19
        RR-6 ground controls were misclassified by the primary pathway model.
      </p>
      <h2>Scope</h2>
      <p>
        Flight associations cannot isolate microgravity effects. No clinical
        use, calibrated risk assessment or validated abstention.
        Foundation-model inference remains unimplemented.
      </p>
      <p>
        Sources include <a href="https://osdr.nasa.gov/">NASA OSDR</a>,{" "}
        <a href="https://www.ncbi.nlm.nih.gov/geo/">GEO</a>,{" "}
        <a href="https://reactome.org/">Reactome</a> and{" "}
        <a href="https://www.ensembl.org/">Ensembl</a>.
      </p>
      <Link to="/reports">Read protocols and limitations →</Link>
    </>
  );
}
