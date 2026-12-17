import { useEffect, useState, useRef, type ReactNode } from "react";
import { Download, Search, X, ChevronLeft, ChevronRight } from "lucide-react";
import { useNavigate, Link } from "react-router-dom";
import { fmt, useSearch, warning, type Row, type Hit } from "../api/client";
export function Pick({
  label,
  options,
  value,
  onChange,
  names = {},
}: {
  label: string;
  options: string[];
  value: string;
  onChange: (s: string) => void;
  names?: Record<string, string>;
}) {
  return (
    <label>
      {label}
      <select value={value} onChange={(e) => onChange(e.target.value)}>
        {options.map((k) => (
          <option key={k} value={k}>
            {names[k] ?? k.replaceAll("_", " ")}
          </option>
        ))}
      </select>
    </label>
  );
}
export function Multi({
  label,
  options,
  value,
  onChange,
  names = {},
}: {
  label: string;
  options: string[];
  value: string[];
  onChange: (s: string[]) => void;
  names?: Record<string, string>;
}) {
  return (
    <details className="multi">
      <summary>
        {label} · {value.length || "All"}
      </summary>
      <div>
        {options.map((k) => (
          <label key={k}>
            <input
              type="checkbox"
              checked={value.includes(k)}
              onChange={() =>
                onChange(
                  value.includes(k)
                    ? value.filter((i) => i !== k)
                    : [...value, k],
                )
              }
            />
            {names[k] ?? k.replaceAll("_", " ")}
          </label>
        ))}
      </div>
    </details>
  );
}
export function Head({
  title,
  children,
}: {
  title: string;
  children: ReactNode;
}) {
  return (
    <header className="heading">
      <h1>{title}</h1>
      <p>{children}</p>
    </header>
  );
}
export function Notice() {
  return <aside className="notice">{warning}</aside>;
}
export function save(data: BlobPart, name: string, type = "text/csv") {
  const anchor = document.createElement("a");
  anchor.href = URL.createObjectURL(new Blob([data], { type }));
  anchor.download = name;
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(anchor.href), 60000);
}
export function csv(rows: Row[]) {
  const keys = Object.keys(rows[0] ?? {});
  const cell = (v: Row[string]) =>
    '"' + String(v ?? "").replaceAll('"', '""') + '"';
  return [
    keys.map(cell).join(","),
    ...rows.map((r) => keys.map((k) => cell(r[k])).join(",")),
  ].join("\r\n");
}
export function Export({ rows, name }: { rows: Row[]; name: string }) {
  return (
    <button
      disabled={!rows.length}
      onClick={() => save(csv(rows), name + ".csv")}
    >
      <Download />
      {name} CSV
    </button>
  );
}
export function Table({
  rows,
  cols,
  title,
  limit = 10,
}: {
  rows: Row[];
  cols?: string[];
  title: string;
  limit?: number;
}) {
  const [page, setPage] = useState(0),
    [order, sort] = useState(""),
    [rev, reverse] = useState(false);
  const n = Math.max(1, Math.ceil(rows.length / limit)),
    p = Math.min(page, n - 1);
  if (!rows.length)
    return (
      <p className="empty">
        No matching {title.toLowerCase()}. Try another selection.
      </p>
    );
  const fields = cols ?? Object.keys(rows[0]);
  const list = order
    ? [...rows].sort(
        (a, b) =>
          (typeof a[order] === "number" && typeof b[order] === "number"
            ? Number(a[order]) - Number(b[order])
            : String(a[order]).localeCompare(String(b[order]), "en", {
                numeric: true,
              })) * (rev ? -1 : 1),
      )
    : rows;
  return (
    <section className="table">
      <div className="line">
        <h3>
          {title} <small>{rows.length}</small>
        </h3>
        <Export name={title} rows={list} />
      </div>
      <div className="scroll" tabIndex={0}>
        <table>
          <thead>
            <tr>
              {fields.map((k) => (
                <th key={k}>
                  <button
                    onClick={() => {
                      reverse(order === k && !rev);
                      sort(k);
                      setPage(0);
                    }}
                  >
                    {k.replaceAll("_", " ")}
                    {order === k ? (rev ? " ↓" : " ↑") : ""}
                  </button>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {list.slice(p * limit, (p + 1) * limit).map((r, i) => (
              <tr key={i}>
                {fields.map((k) => (
                  <td key={k}>
                    {String(r[k]).startsWith("https://") ? (
                      <a href={String(r[k])}>Source ↗</a>
                    ) : (
                      fmt(r[k])
                    )}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {n > 1 && (
        <div className="pager">
          <button
            aria-label="Previous page"
            disabled={!p}
            onClick={() => setPage(p - 1)}
          >
            <ChevronLeft />
          </button>
          {p + 1} / {n}
          <button
            aria-label="Next page"
            disabled={p === n - 1}
            onClick={() => setPage(p + 1)}
          >
            <ChevronRight />
          </button>
        </div>
      )}
    </section>
  );
}
export function Finder({ pick }: { pick?: (hit: Hit) => void }) {
  const [text, set] = useState(""),
    [q, query] = useState(""),
    [idx, index] = useState(0),
    [open, show] = useState(false);
  const ref = useRef<HTMLInputElement>(null),
    go = useNavigate();
  useEffect(() => {
    const id = setTimeout(() => query(text.trim()), 160);
    return () => clearTimeout(id);
  }, [text]);
  useEffect(() => {
    if (pick) return;
    function listener(e: KeyboardEvent) {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        ref.current?.focus();
      }
    }
    window.addEventListener("keydown", listener);
    return () => window.removeEventListener("keydown", listener);
  }, [pick]);
  const res = useSearch(q, pick ? "Gene" : ""),
    hits = res.data?.records ?? [];
  function choose(h: Hit) {
    if (pick) pick(h);
    else go(h.url);
    show(false);
    set("");
    ref.current?.blur();
  }
  const id = pick ? "gene-options" : "global-options";
  return (
    <div
      className="finder"
      onBlur={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget)) show(false);
      }}
    >
      <Search />
      <input
        role="combobox"
        autoComplete="off"
        ref={ref}
        aria-expanded={open && !!text}
        aria-controls={id}
        aria-activedescendant={open && hits[idx] ? id + idx : undefined}
        aria-label={pick ? "Find a gene" : "Global search"}
        placeholder={
          pick
            ? "Add a gene by symbol or Ensembl ID"
            : "Search genes, missions, pathways…"
        }
        value={text}
        onFocus={() => show(true)}
        onChange={(e) => {
          set(e.target.value);
          show(true);
          index(0);
        }}
        onKeyDown={(e) => {
          if (e.key === "Escape") {
            show(false);
            ref.current?.blur();
          }
          if (e.key === "Enter" && hits[idx] && q === text.trim())
            choose(hits[idx]);
          if (e.key.startsWith("Arrow") && hits.length) {
            e.preventDefault();
            const i =
              (idx + (e.key === "ArrowDown" ? 1 : -1) + hits.length) %
              hits.length;
            index(i);
            document
              .getElementById(id + i)
              ?.scrollIntoView({ block: "nearest" });
          }
        }}
      />
      {text ? (
        <button aria-label="Clear search" onClick={() => set("")}>
          <X />
        </button>
      ) : (
        !pick && <kbd>Ctrl K</kbd>
      )}
      {text && open && (
        <div id={id} role="listbox">
          {res.isError
            ? "Search unavailable"
            : res.isFetching || q !== text.trim()
              ? "Searching…"
              : hits.length
                ? hits.map((h, i) => (
                    <button
                      key={h.url + i}
                      id={id + i}
                      role="option"
                      aria-selected={i === idx}
                      onMouseDown={(e) => e.preventDefault()}
                      onClick={() => choose(h)}
                    >
                      <small>{h.category}</small>
                      <span>
                        {h.title}
                        <small>{h.detail}</small>
                      </span>
                    </button>
                  ))
                : "No matches. Try C3 or RR-6."}
        </div>
      )}
    </div>
  );
}
export function Hint({ term }: { term: string }) {
  return <Link to={"/glossary?q=" + encodeURIComponent(term)}>{term}</Link>;
}
