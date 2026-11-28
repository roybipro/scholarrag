import type { Claim, ClaimLabel } from "./api";

export type Segment = { kind: "text"; text: string } | { kind: "cite"; n: number };

const MARKER = /\[(\d+(?:\s*,\s*\d+)*)\]/g;

/** Split streamed answer text into prose and citation markers ("[1]", "[2, 3]"). */
export function segment(text: string): Segment[] {
  const out: Segment[] = [];
  let last = 0;
  for (const m of text.matchAll(MARKER)) {
    if (m.index > last) out.push({ kind: "text", text: text.slice(last, m.index) });
    for (const n of (m[1] ?? "").split(",")) out.push({ kind: "cite", n: Number(n.trim()) });
    last = m.index + m[0].length;
  }
  if (last < text.length) out.push({ kind: "text", text: text.slice(last) });
  return out;
}

/** Hide a trailing, half-streamed marker such as "[1" so it doesn't flash as text. */
export function trimPartialMarker(text: string): string {
  return text.replace(/\[[\d,\s]*$/, "");
}

export const LABEL_TEXT: Record<ClaimLabel, string> = {
  supported: "Supported by the cited passage",
  partially_supported: "Only partly supported by the cited passage",
  unsupported: "Not supported by the cited passage",
  no_citation: "No source cited",
};

export interface Tally {
  checked: number;
  supported: number;
  partial: number;
  unsupported: number;
  uncited: number;
}

export function tally(claims: Claim[]): Tally {
  const t: Tally = { checked: 0, supported: 0, partial: 0, unsupported: 0, uncited: 0 };
  for (const c of claims) {
    if (c.label === "supported") t.supported++;
    else if (c.label === "partially_supported") t.partial++;
    else if (c.label === "unsupported") t.unsupported++;
    else if (c.label === "no_citation") t.uncited++;
    if (c.label && c.label !== "no_citation") t.checked++;
  }
  return t;
}

/** One plain sentence summarising the check, e.g. "4 of 5 claims are supported by their sources." */
export function summarise(claims: Claim[], checked: boolean): string {
  if (!claims.length) return "";
  const t = tally(claims);
  if (!checked) return "Claims were not checked against their sources.";
  const total = claims.length;
  const parts = [`${t.supported} of ${total} ${total === 1 ? "claim is" : "claims are"} supported by ${total === 1 ? "its source" : "their sources"}`];
  const issues: string[] = [];
  if (t.partial) issues.push(`${t.partial} only partly`);
  if (t.unsupported) issues.push(`${t.unsupported} not supported`);
  if (t.uncited) issues.push(`${t.uncited} without a citation`);
  return issues.length ? `${parts[0]}; ${issues.join(", ")}.` : `${parts[0]}.`;
}

/** Locate the quote inside a passage so it can be highlighted. Falls back to no highlight. */
export function splitOnQuote(text: string, quote: string): [string, string, string] {
  const q = quote.replace(/…$/, "").trim();
  if (!q) return [text, "", ""];
  const i = text.indexOf(q);
  if (i === -1) return [text, "", ""];
  return [text.slice(0, i), text.slice(i, i + q.length), text.slice(i + q.length)];
}
