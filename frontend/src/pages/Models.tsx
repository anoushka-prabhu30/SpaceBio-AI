import { useState } from "react";
import { Link, useLocation, useSearchParams } from "react-router-dom";
import Markdown from "react-markdown";
import { fmt, models, useRows, unique, type Row } from "../api/client";
import {
  Pick,
  Table,
  Multi,
  Head,
  Notice,
  Hint,
  save,
} from "../components/controls";
import Plot from "../components/Plot";
const condition = (x: Row[string]) => (x ? "Flight" : "Ground");
function Specimen({ explain }: { explain: boolean }) {
  const [q] = useSearchParams(),
    [mission, M] = useState(q.get("mission") || "RR-6"),
    [feature, F] = useState(q.get("model") || "pathway_balanced"),
    [id, I] = useState(q.get("id") || "");
  const all = useRows("/predictions"),
    cohort = all
      .filter((r) => r.mission === mission && r.feature === feature)
      .sort((a, b) => Number(a.truth) - Number(b.truth));
  const p = cohort.find((r) => r.prediction_id === id) || cohort[0],
    key = String(p?.prediction_id),
    sample = String(p?.sample_id);
  const terms = useRows("/explanations", { prediction_id: key }, {}, !!p)
    .slice()
    .sort((a, b) => Math.abs(Number(b.shap)) - Math.abs(Number(a.shap)));
  const replay = useRows("/replay", { prediction_id: key }, {}, !!p)[0],
    distances = useRows("/distances", { sample_id: sample }, {}, !!p),
    model = useRows("/models").find((r) => r.feature === feature);
  const paths = useRows("/pathways"),
    genes = useRows("/model_genes"),
    global = useRows("/importance", { feature }),
    arms = useRows("/by_arm", { feature });
  const label = (t: Row[string]) =>
    String(
      paths.find((r) => r.pathway === t)?.name ||
        genes.find((r) => r.gene_id === t)?.symbol ||
        t,
    );
  const rows = terms.map((r) => ({ ...r, shap: r.shap, name: label(r.term) }));
  const names = Object.fromEntries(
    cohort.map((r) => [
      String(r.prediction_id),
      mission +
        " · " +
        condition(r.truth) +
        (r.truth ? " specimen" : " control") +
        " · " +
        String(r.sample_id).split("_").pop() +
        (mission === "RR-6"
          ? " · " + String(r.sample_id).split("_").at(-3)
          : ""),
    ]),
  );
  return (
    <>
      <Head title={explain ? "Explainability" : "Predictions"}>
        Inspect 280 archived decisions across four frozen representations. Each
        mission uses its corresponding evaluation model.
      </Head>
      <Notice />
      <div className="filters">
        <Pick
          label="Mission"
          options={unique(all, "mission")}
          value={mission}
          onChange={M}
        />
        <Pick
          label="Model"
          options={Object.keys(models)}
          names={models}
          value={feature}
          onChange={F}
        />
        <Pick
          label="Specimen"
          options={cohort.map((r) => String(r.prediction_id))}
          names={names}
          value={key}
          onChange={I}
        />
      </div>
      {p ? (
        <>
          <h2>
            {condition(p.truth)} observed · {condition(p.predicted)} predicted
          </h2>
          <p>
            {p.truth !== p.predicted
              ? "Incorrect classification. "
              : "Classification agrees with the recorded condition. "}
            Uncalibrated flight probability{" "}
            {Number(p.probability) > 0.99999
              ? ">0.99999"
              : Number(p.probability).toPrecision(5)}{" "}
            at threshold {model?.threshold}. Decision logit {fmt(p.score)}.
          </p>
          <p>
            {model?.representation} · {p.training_n} training sources ·{" "}
            {cohort.length} held out · version {String(p.version).slice(0, 10)}
          </p>
          <Link
            to={
              (explain ? "/predictions" : "/explain") +
              "?" +
              new URLSearchParams({ mission, model: feature, id: key })
            }
          >
            {explain ? "View diagnostics" : "Explain this decision"} →
          </Link>
          {explain && (
            <>
              <p>
                <Hint term="SHAP" /> divides the difference from a background
                score among features. Positive values increase the flight logit.
                Attribution alone cannot establish a biological cause.
              </p>
              {rows.length > 0 && (
                <Plot
                  title="Changes to the flight logit"
                  height={Math.max(420, rows.length * 29 + 140)}
                  data={[
                    {
                      type: "waterfall",
                      orientation: "h",
                      measure: [
                        "absolute",
                        ...rows.map(() => "relative"),
                        "total",
                      ],
                      y: [
                        "Background",
                        ...rows.map(
                          (r, i) => i + 1 + " " + r.name.slice(0, 15),
                        ),
                        "Decision",
                      ],
                      x: [p.base, ...rows.map((r) => r.shap), 0],
                      text: [
                        "",
                        ...rows.map(
                          (r) => (Number(r.shap) > 0 ? "+" : "") + fmt(r.shap),
                        ),
                        "",
                      ],
                      textposition: "auto",
                      hovertext: [
                        "Baseline",
                        ...rows.map((r) => r.name),
                        "Logit",
                      ],
                      increasing: { marker: { color: "#275bcc" } },
                      decreasing: { marker: { color: "#753abe" } },
                    },
                  ]}
                  layout={{
                    yaxis: { autorange: "reversed", automargin: true },
                    xaxis: { title: { text: "Logit contribution" } },
                  }}
                />
              )}
              <p>
                Blue increases the score and purple decreases it. Background{" "}
                {fmt(p.base)} · reconstructed {fmt(replay?.reconstructed)} ·
                intercept {fmt(p.intercept)}.
              </p>
              <Table
                title="Signed contributions"
                rows={rows}
                cols={["name", "shap", "scaled", "coefficient", "product"]}
              />
              <Table
                title="Mean absolute contribution across decisions"
                rows={global.map((r) => ({ ...r, name: label(r.term) }))}
              />
              <Table
                title="Contributions by mission and condition"
                rows={arms.map((r) => ({ ...r, name: label(r.term) }))}
              />
            </>
          )}
          <h2>Interpretation</h2>
          <p>
            All 19 RR-6 ground controls received flight classifications under
            the balanced pathway model. Severe mission shift makes this
            threshold unreliable. STS-135 adds only four sources. Its
            retrospective results cannot establish generalization.
          </p>
          <Table
            title="Same specimen across models"
            rows={all.filter((r) => r.sample_id === sample)}
            cols={["feature", "truth", "predicted", "probability", "score"]}
          />
          <Table title="Distribution shift where measured" rows={distances} />
          <details>
            <summary>Technical information</summary>
            <pre>{JSON.stringify({ prediction: p, replay }, null, 2)}</pre>
            <button
              disabled={!terms.length || !replay}
              onClick={() =>
                save(
                  JSON.stringify({ prediction: p, replay, terms }),
                  key + ".json",
                  "application/json",
                )
              }
            >
              Explanation JSON
            </button>
          </details>
          <details>
            <summary>Model card</summary>
            <Markdown>{String(model?.card || "")}</Markdown>
          </details>
        </>
      ) : (
        <p>Select a matching specimen.</p>
      )}
    </>
  );
}
const names: Record<string, string> = {
  l2: "L2 logistic",
  elastic: "Elastic net",
  forest: "Random forest",
  xgb: "XGBoost",
  prior: "Class prior",
  svm: "Support vector",
  primary: "Leave one mission out",
  grouped: "Grouped folds",
  external: "External · STS-135",
  stress: "Stress · RR-9",
  ...models,
};
function Bench() {
  const [q] = useSearchParams(),
    a = q.get("algorithm");
  const [filter, set] = useState<Record<string, string[]>>({
    model: [a || "l2"],
    feature: a ? [] : ["pathway_balanced", "top25"],
    analysis: a ? [] : ["primary"],
    fold: ["pooled"],
  });
  const folds = useRows("/folds"),
    metrics = useRows("/metrics"),
    curves = useRows("/curves"),
    cost = useRows("/costs"),
    stable = useRows("/stability");
  const family = (m: Row[string]) =>
    m === "xgb" || m === "forest"
      ? "Trees"
      : m === "prior"
        ? "Baseline"
        : m === "svm"
          ? "Margin"
          : "Logistic";
  const match = (r: Row, skip = false) =>
    Object.entries(filter).every(
      ([k, v]) =>
        !v.length ||
        (skip && k === "fold") ||
        v.includes(
          k === "family" ? family(r.model) : String(r[k] ?? r.average),
        ),
    );
  const lines = curves.filter((r) => match(r)),
    results = [...metrics, ...folds].filter((r) => match(r));
  const plot = (i: number) =>
    lines.slice(0, 6).map((r) => {
      const z: number[][] = JSON.parse(String(r.points));
      return {
        type: "scatter",
        mode: "lines",
        name: [r.analysis, r.feature, r.model, r.fold, "n=" + r.n].join(" · "),
        x: z[i],
        y: z[i + 1],
      };
    });
  return (
    <>
      <Head title="Benchmarks">
        Primary folds hold out entire missions. Pooled scores combine specimens.
        Macro scores weight folds equally. External STS-135 has only four
        sources.
      </Head>
      <Notice />
      <div className="filters">
        {["family", "model", "feature", "analysis", "fold"].map((k, i) => (
          <Multi
            key={k}
            label={
              [
                "Family",
                "Algorithm",
                "Representation",
                "Design",
                "Mission or average",
              ][i]
            }
            options={
              k === "family"
                ? ["Trees", "Baseline", "Logistic", "Margin"]
                : k === "fold"
                  ? ["pooled", "macro", ...unique(folds, k)]
                  : unique([...folds, ...metrics], k)
            }
            names={names}
            value={filter[k] || []}
            onChange={(v) => set({ ...filter, [k]: v })}
          />
        ))}
        <button onClick={() => set({})}>All results</button>
      </div>
      <p>
        <Hint term="AUROC" /> measures ranking.{" "}
        <Hint term="Balanced accuracy" /> weights both classes equally. AP
        summarizes precision over recall. MCC measures prediction correlation.
        Lower Brier scores mean smaller squared probability errors.
      </p>
      <Table
        title="Performance and confusion counts"
        rows={results}
        cols={[
          "analysis",
          "fold",
          "average",
          "model",
          "feature",
          "n",
          "auroc",
          "balanced_accuracy",
          "ap",
          "mcc",
          "brier",
          "tn",
          "fp",
          "fn",
          "tp",
        ]}
      />
      <p>
        Rows are independent evaluations of overlapping data. TN and TP count
        correct ground and flight classifications. FP and FN count their
        respective errors. Showing {Math.min(lines.length, 6)} of {lines.length}{" "}
        available curves. Narrow filters for individual runs. Macro averages
        have no single curve.
      </p>
      {[0, 2].map(
        (i) =>
          lines.length > 0 && (
            <Plot
              key={i}
              title={
                i ? "Precision and recall" : "Receiver operating characteristic"
              }
              height={510}
              layout={{
                legend: { orientation: "h", y: -0.25 },
                xaxis: {
                  title: { text: i ? "Recall" : "False positive rate" },
                },
                yaxis: {
                  title: { text: i ? "Precision" : "True positive rate" },
                },
              }}
              data={plot(i)}
            />
          ),
      )}
      <Table
        title="Training and inference by fold · seconds and MiB"
        rows={cost.filter((r) =>
          match(r, !!filter.fold?.some((x) => ["macro", "pooled"].includes(x))),
        )}
      />
      <Table
        title="Feature stability between frozen models"
        rows={stable.filter(
          (r) =>
            !filter.feature?.length ||
            filter.feature.includes(String(r.feature)),
        )}
      />
    </>
  );
}
function Reliability() {
  const predictions = useRows("/predictions", { feature: "pathway_balanced" });
  const [mission, M] = useState("RR-6");
  const confidence = predictions
    .filter((r) => r.mission === mission)
    .map((r) => ({
      ...r,
      confidence: Math.max(Number(r.probability), 1 - Number(r.probability)),
      result: r.truth === r.predicted ? "Correct" : "Error",
    }));
  const c = useRows("/calibration"),
    risk = useRows("/risk"),
    a = useRows("/alarms"),
    d = useRows("/deletion"),
    distance = useRows("/distances");
  return (
    <>
      <Head title="Reliability">
        No validated abstention rule exists. Distance flags can miss errors.
        Small bins make observed rates uncertain.
      </Head>
      <Notice />
      {(
        [
          [c, "mean_p", "observed", "Calibration"],
          [risk, "coverage", "risk", "Risk at retained coverage"],
        ] as const
      ).map(([rows, x, y, title]) => (
        <section key={x}>
          <Plot
            title={title}
            layout={{
              xaxis: {
                title: {
                  text: x === "mean_p" ? "Mean flight probability" : "Coverage",
                },
              },
              yaxis: {
                title: {
                  text:
                    y === "observed"
                      ? "Observed flight fraction"
                      : "Error rate",
                },
              },
            }}
            data={unique(rows, "mission").map((m) => {
              const g = rows
                .filter((r) => r.mission === m)
                .sort((a, b) => Number(a[x]) - Number(b[x]));
              return {
                name: m,
                x: g.map((r) => r[x]),
                y: g.map((r) => r[y]),
                mode: "lines+markers",
              };
            })}
          />
          <Table title={title + " records"} rows={rows} />
        </section>
      ))}
      <h2>Confidence under shift</h2>
      <p>
        For RR-6, a confidence floor of 0.75 retained 37 of 39 decisions
        including all 19 errors. Confidence is the larger class probability.
      </p>
      <Pick
        label="Review mission"
        value={mission}
        onChange={M}
        options={unique(predictions, "mission")}
      />
      <Plot
        title="Balanced pathways · confidence by outcome"
        data={["Correct", "Error"].map((k) => ({
          name: k,
          type: "box",
          boxpoints: "all",
          y: confidence.filter((r) => r.result === k).map((r) => r.confidence),
        }))}
      />
      <Table
        title="Source confidence"
        rows={confidence}
        cols={["sample_id", "result", "confidence"]}
      />
      <Table title="Shift alarms" rows={a} />
      <Table title="Specimen distances" rows={distance} />
      <Table title="Feature deletion sensitivity" rows={d} />
    </>
  );
}
export default function Models() {
  const path = useLocation().pathname;
  return path === "/benchmarks" ? (
    <Bench />
  ) : path === "/reliability" ? (
    <Reliability />
  ) : (
    <Specimen explain={path === "/explain"} />
  );
}
