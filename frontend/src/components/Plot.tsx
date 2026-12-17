import { useEffect, useRef, useState } from "react";
import type {
  PlotlyHTMLElement,
  PlotMouseEvent,
  Data,
  Layout,
} from "plotly.js";
import source from "plotly.js-dist-min/plotly.min.js?url";
import { save } from "./controls";
type Lib = typeof import("plotly.js");
declare global {
  interface Window {
    Plotly: Lib;
  }
}
let lib: Promise<Lib> | undefined;
function load() {
  if (!lib)
    lib = new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = source;
      s.onload = () => resolve(window.Plotly);
      s.onerror = reject;
      document.head.append(s);
    });
  return lib;
}
export type Trace = Record<string, unknown>;
export default function Plot({
  data,
  title,
  layout = {},
  height = 370,
  meta = "",
  pick,
  reset = false,
}: {
  data: Trace[];
  title: string;
  layout?: Trace;
  height?: number;
  meta?: string;
  pick?: (text: string) => void;
  reset?: boolean;
}) {
  const ref = useRef<HTMLDivElement>(null),
    [error, fail] = useState(""),
    [ready, set] = useState(false);
  const config = {
    displaylogo: false,
    responsive: true,
    scrollZoom: reset,
    displayModeBar: true,
  } as const;
  const frame = {
    autosize: true,
    height,
    margin: { l: 55, r: 20, t: 55, b: 60 },
    font: {
      family: "Inter Variable,Arial,sans-serif",
      color: "#36455c",
      size: 12,
    },
    colorway: [
      "#2863d5",
      "#7443ce",
      "#008372",
      "#ce680f",
      "#9c3269",
      "#577411",
      "#175274",
      "#6f7596",
    ],
    paper_bgcolor: "#fff",
    plot_bgcolor: "#fff",
    legend: { orientation: "h", y: 1.15 },
    ...layout,
  };
  const current = useRef({ data, frame, pick });
  current.current = { data, frame, pick };
  const signature = JSON.stringify([data, frame]);
  useEffect(() => {
    const el = ref.current!;
    let live = true;
    const resize = new ResizeObserver(() => {
      if (
        window.Plotly &&
        el.isConnected &&
        el.offsetWidth > 0 &&
        el.children.length
      )
        window.Plotly.Plots.resize(el);
    });
    load()
      .then(async (p) => {
        if (!live) return;
        const spec = current.current;
        const plot = await p.newPlot(
          el,
          spec.data as Data[],
          spec.frame as Partial<Layout>,
          config,
        );
        if (!live) return;
        plot.on("plotly_click", (e: PlotMouseEvent) => {
          const id = e.points[0]?.customdata;
          if (typeof id === "string") current.current.pick?.(id);
        });
        resize.observe(el);
        set(true);
      })
      .catch(() => {
        if (live)
          fail("Chart unavailable. Use the data table or enable WebGL.");
      });
    return () => {
      live = false;
      resize.disconnect();
      if (window.Plotly) window.Plotly.purge(el);
    };
  }, [signature]);
  async function download(fmt: string) {
    const plot = ref.current as unknown as PlotlyHTMLElement;
    if (fmt === "html") {
      const script = await (await fetch(source)).text();
      const json = JSON.stringify([data, frame]).replaceAll("<", "\\u003c");
      save(
        '<meta charset="utf-8"><div id="notes"></div><div id="plot"></div><script>' +
          script +
          '</script><script>document.getElementById("notes").textContent=' +
          JSON.stringify(title + " · " + meta).replaceAll("<", "\\u003c") +
          ';Plotly.newPlot("plot",...' +
          json +
          ",{responsive:true})</script>",
        title + ".html",
        "text/html",
      );
      return;
    }
    await window.Plotly.downloadImage(plot, {
      format: fmt as "png" | "svg",
      filename: title,
      width: 1400,
      height: Math.max(740, height + 180),
      scale: fmt === "png" ? 2 : 1,
    });
  }
  const webgl = data.some(
    (d) => String(d.type).endsWith("gl") || d.type === "scatter3d",
  );
  return (
    <section className="plot">
      <div className="line">
        <h3>{title}</h3>
        <div className="tools">
          {reset && (
            <button
              onClick={() =>
                window.Plotly.relayout(ref.current!, {
                  "scene.camera": { eye: { x: 1.25, y: 1.25, z: 1.25 } },
                } as Partial<Layout>)
              }
            >
              Reset camera
            </button>
          )}
          {["png", ...(webgl ? [] : ["svg"]), "html"].map((k) => (
            <button
              key={k}
              disabled={!ready}
              onClick={() =>
                download(k).catch(() => fail("Could not export this plot."))
              }
            >
              {k.toUpperCase()}
            </button>
          ))}
        </div>
      </div>
      {!ready && !error && <small role="status">Preparing chart…</small>}
      {error && <p role="alert">{error}</p>}
      <div ref={ref} role="region" aria-label={title} style={{ height }} />
      <small>{meta}</small>
    </section>
  );
}
