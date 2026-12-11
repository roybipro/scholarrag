// Pure helpers for the Compare page (US-6).
import type { Claim, CompareResponse, DocumentInfo, QueryResponse } from "./api";

export const MIN_PAPERS = 2;
export const MAX_PAPERS = 10; // the API's limit

/** Papers whose title, tags, authors or year contain every word typed. */
export function filterPapers(docs: DocumentInfo[], text: string): DocumentInfo[] {
  const words = text.toLowerCase().split(/\s+/).filter(Boolean);
  if (!words.length) return docs;
  return docs.filter((d) => {
    const hay = [d.title, ...d.tags, ...d.authors, d.year ?? ""].join(" ").toLowerCase();
    return words.every((w) => hay.includes(w));
  });
}

/** Table cells can't hold pipes or line breaks. */
const cell = (s: string) => s.replace(/\s+/g, " ").trim().replace(/\\/g, "\\\\").replace(/\|/g, "\\|");

/** Warnings travel with the claim, so a copied table doesn't hide a failed check. */
const FLAG: Partial<Record<NonNullable<Claim["label"]>, string>> = {
  partially_supported: "only partly supported",
  unsupported: "not supported by source",
  no_citation: "no source cited",
};

function claimText(c: Claim): string {
  const marks = c.citations.map((n) => `[${n}]`).join("");
  const flag = c.label && FLAG[c.label];
  return `${c.text}${marks && ` ${marks}`}${flag ? ` (${flag})` : ""}`;
}

function sources(r: QueryResponse): string {
  return r.citations.map((c) => `[${c.index}] p. ${c.page}${c.ocr ? " (OCR)" : ""}`).join(", ");
}

/** The comparison as a Markdown table, one row per paper. */
export function comparisonMarkdown(result: CompareResponse): string {
  const rows = result.papers.map(({ title, response: r }) => {
    const answer = r.refused ? "Not found in the passages searched" : r.claims.map(claimText).join(" ") || r.answer;
    return `| ${cell(title)} | ${cell(answer)} | ${cell(sources(r))} |`;
  });
  // Without this line, an unchecked table looks like one in which every claim passed.
  const unchecked = result.papers.some(({ response: r }) => r.claims.length > 0 && r.faithfulness === null);
  const table = [`| Paper | ${cell(result.dimension)} | Sources |`, "| --- | --- | --- |", ...rows].join("\n") + "\n";
  return unchecked ? `${table}\nClaims were not checked against their sources.\n` : table;
}
