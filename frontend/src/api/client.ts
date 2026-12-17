import { useQuery } from "@tanstack/react-query";
import type { components, paths } from "./schema";
export type Row = components["schemas"]["Page"]["records"][number];
export type Hit = components["schemas"]["Hit"];
type Endpoint = keyof paths;
export type Filters = Record<string, string | number>;
export async function request<T>(
  path: Endpoint,
  params: Filters,
  signal?: AbortSignal,
): Promise<T> {
  const url = new URL("/api" + path, location.origin);
  Object.entries(params).forEach(([k, v]) =>
    url.searchParams.set(k, String(v)),
  );
  const r = await fetch(url, { signal });
  if (!r.ok)
    throw Error(
      r.status === 422
        ? "Check the selected filters."
        : "The local research service is unavailable.",
    );
  return r.json();
}
export function useRows(
  path: Endpoint,
  filters: Filters = {},
  extra: Filters = {},
  enabled = true,
) {
  const q = useQuery({
    queryKey: [path, filters, extra],
    queryFn: ({ signal }) =>
      request<components["schemas"]["Page"]>(
        path,
        { filters: JSON.stringify(filters), limit: 5000, ...extra },
        signal,
      ),
    enabled,
    throwOnError: true,
  });
  return q.data?.records ?? [];
}
export function useSearch(q: string, category = "") {
  return useQuery({
    queryKey: ["search", q, category],
    queryFn: ({ signal }) =>
      request<components["schemas"]["Results"]>(
        "/search",
        { q, category },
        signal,
      ),
    enabled: !!q.trim(),
  });
}
export const fmt = (n: Row[string]) =>
  n == null
    ? "Unavailable"
    : typeof n === "number"
      ? Number.isInteger(n)
        ? String(n)
        : Math.abs(n) < 0.001
          ? n.toExponential(2)
          : n.toFixed(3)
      : String(n);
export const unique = (rows: Row[], key: string) =>
  [...new Set(rows.map((r) => String(r[key])))].sort();
export const models: Record<string, string> = {
  pathway_balanced: "Balanced pathways",
  stable25: "Stable 25",
  top25: "Top 25",
  panels: "Biological panels",
};
export const warning =
  "Research only. Model probabilities are not reliably calibrated across missions. Results must not be used for operational decisions.";
