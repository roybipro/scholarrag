// Pure helpers for showing a document's bibliographic metadata (FR-6).

export const MAX_BYLINE_AUTHORS = 3;

/** "A, B, C et al." for long lists; empty string when there are no authors. */
export function formatAuthors(authors: string[], max = MAX_BYLINE_AUTHORS): string {
  const names = authors.map((a) => a.trim()).filter(Boolean);
  if (names.length <= max) return names.join(", ");
  return `${names.slice(0, max).join(", ")} et al.`;
}

/** "Venue, 2020", "Venue", "2020" or "" depending on what exists. */
export function formatVenue(venue: string | null, year: number | null): string {
  return [venue?.trim(), year ?? undefined].filter((p) => p !== undefined && p !== "").join(", ");
}

/** Link target for a DOI. The value is user data, so it is only ever used as a URL. */
export function doiUrl(doi: string | null): string | null {
  const d = doi?.trim();
  return d ? `https://doi.org/${encodeURI(d)}` : null;
}
