import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { ArrowRight, ArrowUpRight, Pause, Play } from "lucide-react";
function Helix() {
  const el = useRef<HTMLDivElement>(null);
  const [motion, set] = useState(
      !matchMedia("(prefers-reduced-motion: reduce)").matches,
    ),
    [ready, ok] = useState(false);
  useEffect(() => {
    let gone = false,
      dispose: undefined | (() => void);
    import("../components/helix")
      .then((m) => {
        if (!gone && el.current) {
          dispose = m.draw(el.current);
          ok(!!dispose);
        }
      })
      .catch(() => ok(false));
    return () => {
      gone = true;
      dispose?.();
    };
  }, []);
  return (
    <figure>
      <div
        ref={el}
        className="molecule"
        data-moving={motion}
        role="img"
        aria-label="Illustrative double helix with paired bases"
      >
        {!ready && (
          <svg viewBox="0 0 400 400" aria-label="Static DNA diagram">
            <g transform="rotate(38 200 200)">
              {Array.from({ length: 70 }, (_, i) => {
                const a = 75 * Math.sin(i * 0.19);
                return (
                  <g key={i}>
                    <path
                      d={`M${200 + a} ${6 * i}h${-2 * a}`}
                      stroke="#b8b3fe"
                      strokeWidth={i % 3 === 0 ? 4 : 0}
                    />
                    <circle cx={200 + a} cy={6 * i} r={7} fill="#285bde" />
                    <circle cx={200 - a} cy={6 * i} r={7} fill="#09966f" />
                  </g>
                );
              })}
            </g>
          </svg>
        )}
      </div>
      <figcaption>
        {ready && (
          <button
            aria-label={motion ? "Pause motion" : "Play motion"}
            onClick={() => set(!motion)}
          >
            {motion ? <Pause /> : <Play />}
          </button>
        )}
        Illustrative DNA structure
      </figcaption>
    </figure>
  );
}
export default function Home() {
  return (
    <>
      <section className="hero">
        <div className="heroText">
          <div className="eyebrow">
            <i />
            Spaceflight biology
          </div>
          <h1>
            Understanding
            <br />
            biology{" "}
            <span>
              beyond
              <br />
              Earth.
            </span>
          </h1>
          <p>
            Explore how gene expression changes in spaceflight and why a model
            that works on one mission can fail on another.
          </p>
          <div className="actions">
            <Link className="primary" to="/atlas">
              Explore the Atlas <ArrowRight />
            </Link>
            <Link to="/reports">
              View research findings <ArrowUpRight />
            </Link>
          </div>
        </div>
        <Helix />
      </section>
      <section className="strip">
        {[
          ["8", "NASA datasets"],
          ["52,996", "Cell observations · 8 mice"],
          ["6", "ML algorithms"],
          ["280", "Verified explanations"],
        ].map(([n, l]) => (
          <div key={n}>
            <strong>{n}</strong>
            {l}
          </div>
        ))}
      </section>
      <div className="sectionTitle">
        <h2>What travels across missions?</h2>
        <Link to="/missions">
          Compare missions <ArrowRight />
        </Link>
      </div>
      <div className="findings">
        <article>
          <h3>Balanced accuracy by mission</h3>
          <p>Frozen pathway classifier · source counts in parentheses</p>
          {[
            ["RR-1 (6)", 100],
            ["RR-3 (12)", 66.7],
            ["RR-6 (39)", 50],
            ["RR-9 (9)", 50],
            ["STS-135 (4)", 100],
          ].map(([k, v]) => (
            <div className="track" key={k}>
              {k}
              <div>
                <div style={{ width: v + "%" }} />
              </div>
              {v}%
            </div>
          ))}
          <small>
            Development folds, RR-9 stress test and STS-135 replication. The
            vertical line marks chance.
          </small>
        </article>
        <article>
          <Link to="/reliability">
            <h3>
              Why did RR-6 fail? <ArrowUpRight />
            </h3>
          </Link>
          <p>
            All 19 ground controls were classified as flight. High confidence
            did not protect against these errors.
          </p>
          <Link to="/explain?mission=STS-135">
            <h3>
              Four correct calls on STS-135 <ArrowUpRight />
            </h3>
          </Link>
          <p>
            Two animals per arm leave substantial uncertainty. Trace the
            contributions behind each decision.
          </p>
        </article>
      </div>
      <p>
        Independent analysis of public NASA OSDR and NCBI GEO mouse studies.{" "}
        <Link to="/methods">Read the methodology</Link>
      </p>
    </>
  );
}
