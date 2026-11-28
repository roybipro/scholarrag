import { describe, expect, it } from "vitest";
import { segment, splitOnQuote, summarise, trimPartialMarker } from "./answer";
import type { Claim } from "./api";

describe("segment", () => {
  it("splits prose and markers, expanding grouped markers", () => {
    expect(segment("Dense helps [1]. Hybrid too [2, 3].")).toEqual([
      { kind: "text", text: "Dense helps " },
      { kind: "cite", n: 1 },
      { kind: "text", text: ". Hybrid too " },
      { kind: "cite", n: 2 },
      { kind: "cite", n: 3 },
      { kind: "text", text: "." },
    ]);
  });
  it("leaves bracketed non-numbers alone", () => {
    expect(segment("see [a] and [1a]")).toEqual([{ kind: "text", text: "see [a] and [1a]" }]);
  });
  it("hides a half-streamed marker", () => {
    expect(trimPartialMarker("Dense helps [1")).toBe("Dense helps ");
    expect(trimPartialMarker("Dense helps [1].")).toBe("Dense helps [1].");
  });
});

const claim = (label: Claim["label"]): Claim => ({ text: "x", citations: [1], label, rationale: null });

describe("summarise", () => {
  it("counts labels in plain words", () => {
    expect(summarise([claim("supported"), claim("supported")], true)).toBe(
      "2 of 2 claims are supported by their sources.",
    );
    expect(
      summarise([claim("supported"), claim("partially_supported"), claim("unsupported"), claim("no_citation")], true),
    ).toBe("1 of 4 claims are supported by their sources; 1 only partly, 1 not supported, 1 without a citation.");
    expect(summarise([claim("supported")], true)).toBe("1 of 1 claim is supported by its source.");
    expect(summarise([claim(null)], false)).toBe("Claims were not checked against their sources.");
    expect(summarise([], true)).toBe("");
  });
});

describe("splitOnQuote", () => {
  it("finds the quoted span, tolerating a trailing ellipsis", () => {
    expect(splitOnQuote("abc def ghi", "def…")).toEqual(["abc ", "def", " ghi"]);
    expect(splitOnQuote("abc", "zzz")).toEqual(["abc", "", ""]);
  });
});
