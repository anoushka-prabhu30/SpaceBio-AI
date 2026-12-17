import { lazy, Suspense, useState, useRef, useEffect } from "react";
import { createRoot } from "react-dom/client";
import {
  BrowserRouter,
  Routes,
  Route,
  NavLink,
  Link,
  useLocation,
} from "react-router-dom";
import {
  QueryClientProvider,
  QueryClient,
  useIsFetching,
  useQuery,
} from "@tanstack/react-query";
import {
  PanelLeft,
  Menu,
  LayoutGrid,
  Database,
  ScatterChart,
  Dna,
  Orbit,
  ScanLine,
  ChartColumn,
  ChartNoAxesGantt,
  ShieldCheck,
  Waypoints,
  Network,
  BookOpen,
  FlaskConical,
  FileText,
  Library,
  X,
} from "lucide-react";
import "@fontsource-variable/inter";
import "./styles.css";
import { Finder } from "./components/controls";
import { request } from "./api/client";
import Home from "./pages/Home";
import { Boundary } from "./components/Boundary";
const Atlas = lazy(() => import("./pages/Atlas")),
  Data = lazy(() => import("./pages/Data")),
  Models = lazy(() => import("./pages/Models")),
  Bio = lazy(() => import("./pages/Biology")),
  Project = lazy(() => import("./pages/Project"));
const links = [
  ["Overview", "", LayoutGrid, Home],
  ["Datasets", "datasets", Database, Data],
  ["Mission comparison", "missions", Orbit, Data],
  ["Genomic Atlas", "atlas", ScatterChart, Atlas],
  ["Gene Explorer", "genes", Dna, Data],
  ["Predictions", "predictions", ScanLine, Models],
  ["Benchmarks", "benchmarks", ChartColumn, Models],
  ["Explainability", "explain", ChartNoAxesGantt, Models],
  ["Reliability", "reliability", ShieldCheck, Models],
  ["Pathways", "pathways", Waypoints, Bio],
  ["Networks", "networks", Network, Bio],
  ["Methodology", "methods", BookOpen, Project],
  ["Experiments", "experiments", FlaskConical, Project],
  ["Glossary", "glossary", Library, Project],
  ["Research reports", "reports", FileText, Project],
] as const;
function Mark() {
  return (
    <svg
      viewBox="0 0 36 36"
      width="33"
      fill="none"
      stroke="currentColor"
      strokeWidth="2.7"
    >
      <ellipse cx="18" cy="18" rx="7" ry="18" transform="rotate(42 18 18)" />
      <path d="M5 12C5 22 28 33 31 24M15 9q7 1 12 7" strokeLinecap="round" />
      <circle
        cx="9"
        cy="8"
        r="3"
        fill="currentColor"
        stroke="white"
        strokeWidth="1"
      />
    </svg>
  );
}
function Shell() {
  const [mini, toggle] = useState(localStorage.getItem("compact") === "1"),
    drawer = useRef<HTMLDialogElement>(null),
    loc = useLocation();
  const { data } = useQuery({
    queryKey: ["health"],
    queryFn: ({ signal }) => request<{ mode: string }>("/health", {}, signal),
  });
  const busy = useIsFetching();
  useEffect(() => {
    window.scrollTo(0, 0);
    drawer.current?.close();
    document.title =
      (links.find((v) => "/" + v[1] === loc.pathname)?.[0] ?? "Research") +
      " · SpaceBio AI";
  }, [loc]);
  function nav(mobile = false) {
    return (
      <>
        <div className="brand">
          <Link to="/" aria-label="SpaceBio AI">
            <Mark />
            <span>SpaceBio AI</span>
          </Link>
          {mobile && (
            <button
              onClick={() => drawer.current?.close()}
              aria-label="Close menu"
            >
              <X />
            </button>
          )}
        </div>
        <nav aria-label="Research sections">
          {links.map(([text, url, Icon], i) => (
            <div key={url}>
              {[0, 5, 9, 11].includes(i) && (
                <h4>
                  {
                    {
                      0: "Explore",
                      5: "Machine learning",
                      9: "Biology",
                      11: "Project",
                    }[i]
                  }
                </h4>
              )}
              <NavLink to={"/" + url} aria-label={text} title={text}>
                <Icon />
                <span>{text}</span>
              </NavLink>
            </div>
          ))}
        </nav>
      </>
    );
  }
  return (
    <div className={mini ? "shell mini" : "shell"}>
      <a className="skip" href="#content">
        Skip to content
      </a>
      <aside className="rail">{nav()}</aside>
      <dialog ref={drawer}>{nav(true)}</dialog>
      <div className="surface">
        <div className="bar">
          <button
            className="collapse"
            aria-label="Toggle sidebar"
            aria-expanded={!mini}
            onClick={() => {
              localStorage.setItem("compact", mini ? "0" : "1");
              toggle(!mini);
            }}
          >
            <PanelLeft />
          </button>
          <button
            className="mobile"
            aria-label="Open navigation"
            onClick={() => drawer.current?.showModal()}
          >
            <Menu />
          </button>
          <Link className="mobile" aria-label="Overview" to="/">
            <Mark />
          </Link>
          <Finder />
          <span className="mode">
            <i />
            {data ? data.mode + " mode" : "Connecting"}
            <span>Research only</span>
          </span>
        </div>
        {busy > 0 && (
          <div role="status" className="busy">
            Loading records…
          </div>
        )}
        <main id="content" key={loc.key}>
          <Boundary>
            <Suspense fallback={<p role="status">Loading workspace…</p>}>
              <Routes>
                {links.map(([, url, , Page]) => (
                  <Route key={url} path={"/" + url} element={<Page />} />
                ))}
                <Route
                  path="*"
                  element={<Link to="/">Return to overview</Link>}
                />
              </Routes>
            </Suspense>
          </Boundary>
        </main>
        <footer>
          Developed by Anoushka Prabhu at Johns Hopkins University.
          <br />
          Independent research. No institutional endorsement.
        </footer>
      </div>
    </div>
  );
}
const client = new QueryClient({
  defaultOptions: {
    queries: { staleTime: 120000, retry: 1, refetchOnWindowFocus: false },
  },
});
createRoot(document.getElementById("root")!).render(
  <BrowserRouter>
    <QueryClientProvider client={client}>
      <Shell />
    </QueryClientProvider>
  </BrowserRouter>,
);
