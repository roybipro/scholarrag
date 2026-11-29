import { describe, expect, it } from "vitest";
import { doiUrl, formatAuthors, formatVenue } from "./docs";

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
