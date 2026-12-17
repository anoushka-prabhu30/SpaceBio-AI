import { afterEach, it, expect, vi } from "vitest";
import { cleanup, render, screen, fireEvent } from "@testing-library/react";
import { Table, Notice, csv, Multi, Pick } from "./components/controls";
import { request, warning, fmt } from "./api/client";
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});
it("preserves warning text", () => {
  render(<Notice />);
  expect(screen.getByText(warning)).toBeTruthy();
});
it("preserves zeros and unavailable fields", () => {
  expect(fmt(null)).toBe("Unavailable");
  expect(fmt(0)).toBe("0");
});
it("exports commas and quotes", () =>
  expect(csv([{ x: '"a,b"', y: 0 }])).toBe('"x","y"\r\n"""a,b""","0"'));
it("sorts numeric values and pages", () => {
  render(<Table title="Scores" limit={1} rows={[{ n: 0.12 }, { n: -0.4 }]} />);
  fireEvent.click(screen.getByText("n"));
  expect(screen.getByText("-0.400")).toBeTruthy();
  fireEvent.click(screen.getByLabelText("Next page"));
  expect(screen.getByText("0.120")).toBeTruthy();
});
it("reports missing selections", () => {
  render(<Table title="Scores" rows={[]} />);
  expect(screen.getByText(/No matching/)).toBeTruthy();
});
it("combines model filters", () => {
  const cb = vi.fn();
  render(
    <Multi label="Compare" value={["a"]} options={["a", "b"]} onChange={cb} />,
  );
  fireEvent.click(screen.getByLabelText("b"));
  expect(cb).toHaveBeenCalledWith(["a", "b"]);
});
it("exposes native accessible selection", () => {
  const cb = vi.fn();
  render(
    <Pick label="Marker" options={["C3", "C4b"]} value="C3" onChange={cb} />,
  );
  fireEvent.change(screen.getByRole("combobox"), { target: { value: "C4b" } });
  expect(cb).toHaveBeenCalledWith("C4b");
});
it("handles service failure", async () => {
  vi.stubGlobal("fetch", async () => new Response("", { status: 503 }));
  await expect(request("/health", {})).rejects.toThrow(/unavailable/);
});
it("encodes search text", async () => {
  vi.stubGlobal("fetch", async (url: URL) =>
    Response.json(url.searchParams.get("q")),
  );
  expect(await request("/search", { q: "a&b" })).toBe("a&b");
});
