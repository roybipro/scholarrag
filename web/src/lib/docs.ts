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

/** Success line for an indexed upload; notes when OCR was used to read the text. */
export function indexedMessage(numChunks: number, ocr?: boolean): string {
  return `Added, ${numChunks} passages indexed${ocr ? " (text read with OCR)" : ""}`;
}

/** How much of the paper a summary is based on, so a partial reading is never hidden. */
export function coverageNote(read: number, total: number): string {
  if (read >= total) return total === 1 ? "Based on the paper's only passage." : `Based on all ${total} passages.`;
  return `Based on ${read} of ${total} passages, spread over the paper's sections.`;
}

export const MAX_LISTED_KEYS = 5;

/** Outcome line for a .bib upload, e.g. "Linked 3 papers from refs.bib. No paper for 2 entries: a, b". */
export function bibUploadMessage(
  filename: string,
  result: { bib_linked: Record<string, string>; bib_unmatched: string[] },
  maxKeys = MAX_LISTED_KEYS,
): string {
  const n = Object.keys(result.bib_linked).length;
  let msg = `Linked ${n} ${n === 1 ? "paper" : "papers"} from ${filename}.`;
  const miss = result.bib_unmatched;
  if (miss.length > 0) {
    const shown = miss.slice(0, maxKeys).join(", ");
    const more = miss.length > maxKeys ? ` and ${miss.length - maxKeys} more` : "";
    msg += ` No paper for ${miss.length} ${miss.length === 1 ? "entry" : "entries"}: ${shown}${more}`;
  }
  return msg;
}
