import { describe, expect, it } from "vitest";
import type { Claim, Citation, CompareResponse, DocumentInfo, QueryResponse } from "./api";
import { comparisonMarkdown, filterPapers } from "./compare";

const doc = (id: string, patch: Partial<DocumentInfo> = {}): DocumentInfo => ({
  id, title: id, file_hash: "", path: "", year: null, tags: [], status: "indexed", num_pages: 1,
  num_chunks: 1, authors: [], venue: null, doi: null, bibtex_key: null, ...patch,
});

const claim = (text: string, label: Claim["label"], citations = [1]): Claim => ({ text, label, citations, rationale: null });
const cite = (index: number, page: number, ocr = false): Citation => ({
  index, page, ocr, doc_id: "d", title: "T", chunk_id: `c${index}`, quote: "",
});
const response = (patch: Partial<QueryResponse>): QueryResponse => ({
  question: "q", answer: "", refused: false, citations: [], invalid_citations: [], claims: [],
  faithfulness: 1, retrieved_chunks: [], latency_ms: {}, ...patch,
});
const result = (...papers: [string, Partial<QueryResponse>][]): CompareResponse => ({
  dimension: "dataset", question: "q",
  papers: papers.map(([title, r], i) => ({ doc_id: `d${i}`, title, response: response(r) })),
});
const rows = (r: CompareResponse) => comparisonMarkdown(r).trimEnd().split("\n").slice(2);

describe("filterPapers", () => {
  const docs = [
    doc("a", { title: "Dense Retrieval", year: 2020, authors: ["Jane Doe"] }),
    doc("b", { title: "Graph Networks", tags: ["thesis"], year: 2021 }),
  ];
  const ids = (text: string) => filterPapers(docs, text).map((d) => d.id);
  it("keeps everything for a blank filter", () => expect(ids("  ")).toEqual(["a", "b"]));
  it("matches title, tag, author and year, ignoring case", () => {
    expect(ids("DENSE")).toEqual(["a"]);
    expect(ids("thesis")).toEqual(["b"]);
    expect(ids("doe")).toEqual(["a"]);
    expect(ids("2021")).toEqual(["b"]);
  });
  it("needs every word", () => expect(ids("dense 2021")).toEqual([]));
});

describe("comparisonMarkdown", () => {
  it("writes one row per paper with pages for the citations", () =>
    expect(
      comparisonMarkdown(
        result(
          ["A", { claims: [claim("Uses SQuAD.", "supported")], citations: [cite(1, 4)] }],
          ["B", { claims: [claim("Uses MS MARCO.", null, [1, 2])], citations: [cite(1, 2), cite(2, 7, true)] }],
        ),
      ),
    ).toBe(
      "| Paper | dataset | Sources |\n| --- | --- | --- |\n" +
        "| A | Uses SQuAD. [1] | [1] p. 4 |\n" +
        "| B | Uses MS MARCO. [1][2] | [1] p. 2, [2] p. 7 (OCR) |\n",
    ));

  it("keeps the warning on claims that failed the check", () =>
    expect(
      rows(result(["A", { claims: [claim("X.", "unsupported"), claim("Y.", "partially_supported"), claim("Z.", "no_citation", [])] }])),
    ).toEqual(["| A | X. [1] (not supported by source) Y. [1] (only partly supported) Z. (no source cited) |  |"]));

  it("says when a paper does not cover the topic", () =>
    expect(rows(result(["A", { refused: true, answer: "I cannot find this." }]))).toEqual([
      "| A | Not found in the passages searched |  |",
    ]));

  it("escapes pipes and line breaks so the table stays intact", () =>
    expect(rows(result(["A | B", { claims: [claim("p(x|y)\nis used.", "supported", [])] }]))).toEqual([
      "| A \\| B | p(x\\|y) is used. |  |",
    ]));

  it("says so when the claims were not checked", () => {
    const md = comparisonMarkdown(result(["A", { claims: [claim("X.", null)], faithfulness: null }]));
    expect(md.endsWith("|\n\nClaims were not checked against their sources.\n")).toBe(true);
  });

  it("does not call a refusal unchecked", () =>
    expect(comparisonMarkdown(result(["A", { refused: true, faithfulness: null }]))).not.toContain("not checked"));
});
