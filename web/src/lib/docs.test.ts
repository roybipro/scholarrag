import { describe, expect, it } from "vitest";
import { bibUploadMessage, coverageNote, doiUrl, formatAuthors, formatVenue, indexedMessage } from "./docs";

describe("indexedMessage", () => {
  it("plain when no OCR", () => {
    expect(indexedMessage(12)).toBe("Added, 12 passages indexed");
    expect(indexedMessage(12, false)).toBe("Added, 12 passages indexed");
  });
  it("notes OCR", () => expect(indexedMessage(12, true)).toBe("Added, 12 passages indexed (text read with OCR)"));
});

describe("formatAuthors", () => {
  it("returns empty for no authors", () => expect(formatAuthors([])).toBe(""));
  it("joins up to three", () => expect(formatAuthors(["A", "B", "C"])).toBe("A, B, C"));
  it("truncates with et al.", () => expect(formatAuthors(["A", "B", "C", "D"])).toBe("A, B, C et al."));
  it("ignores blank names", () => expect(formatAuthors([" ", "A"])).toBe("A"));
});

describe("formatVenue", () => {
  it("joins venue and year", () => expect(formatVenue("ACL", 2020)).toBe("ACL, 2020"));
  it("handles either alone", () => {
    expect(formatVenue("ACL", null)).toBe("ACL");
    expect(formatVenue(null, 2020)).toBe("2020");
    expect(formatVenue(null, null)).toBe("");
  });
});

describe("doiUrl", () => {
  it("builds a doi.org URL", () => expect(doiUrl("10.1/abc")).toBe("https://doi.org/10.1/abc"));
  it("encodes unsafe characters", () => expect(doiUrl('10.1/a"b <x>')).toBe("https://doi.org/10.1/a%22b%20%3Cx%3E"));
  it("returns null when missing", () => {
    expect(doiUrl(null)).toBeNull();
    expect(doiUrl("  ")).toBeNull();
  });
});

describe("bibUploadMessage", () => {
  it("reports links only", () =>
    expect(bibUploadMessage("r.bib", { bib_linked: { d1: "a", d2: "b" }, bib_unmatched: [] })).toBe(
      "Linked 2 papers from r.bib.",
    ));
  it("singular forms", () =>
    expect(bibUploadMessage("r.bib", { bib_linked: { d1: "a" }, bib_unmatched: ["x"] })).toBe(
      "Linked 1 paper from r.bib. No paper for 1 entry: x",
    ));
  it("caps listed keys", () =>
    expect(
      bibUploadMessage("r.bib", { bib_linked: {}, bib_unmatched: ["a", "b", "c", "d", "e", "f", "g"] }),
    ).toBe("Linked 0 papers from r.bib. No paper for 7 entries: a, b, c, d, e and 2 more"));
});

describe("coverageNote", () => {
  it("says when only part of the paper was read", () =>
    expect(coverageNote(10, 64)).toBe("Based on 10 of 64 passages, spread over the paper's sections."));
  it("says when everything was read", () => expect(coverageNote(3, 3)).toBe("Based on all 3 passages."));
  it("handles a one-passage paper", () => expect(coverageNote(1, 1)).toBe("Based on the paper's only passage."));
});
