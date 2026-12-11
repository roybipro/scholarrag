// Types mirror scholarrag.models (Python). Keep them in sync when the API changes.

export type ClaimLabel = "supported" | "partially_supported" | "unsupported" | "no_citation";

export interface DocumentInfo {
  id: string;
  title: string;
  file_hash: string;
  path: string;
  year: number | null;
  tags: string[];
  status: "indexed" | "no_text_layer" | "failed";
  num_pages: number;
  num_chunks: number;
  authors: string[];
  venue: string | null;
  doi: string | null;
  bibtex_key: string | null;
}

export interface Chunk {
  id: string;
  doc_id: string;
  page: number;
  section: string | null;
  text: string;
  char_start: number;
  char_end: number;
}

export interface RetrievedChunk {
  chunk_id: string;
  doc_id: string;
  title: string;
  page: number;
  section: string | null;
  text: string;
  score: number;
  rank: number;
  dense_score: number | null;
  ocr?: boolean;
}

export interface Citation {
  index: number;
  doc_id: string;
  title: string;
  page: number;
  chunk_id: string;
  quote: string;
  ocr?: boolean;
}

export interface Claim {
  text: string;
  citations: number[];
  label: ClaimLabel | null;
  rationale: string | null;
}

export interface QueryResponse {
  question: string;
  answer: string;
  refused: boolean;
  citations: Citation[];
  invalid_citations: number[];
  claims: Claim[];
  faithfulness: number | null;
  retrieved_chunks: RetrievedChunk[];
  latency_ms: Record<string, number>;
}

export interface PaperSummary {
  doc_id: string;
  title: string;
  passages_read: number;
  passages_total: number;
  response: QueryResponse;
}

export interface CompareRequest {
  doc_ids: string[];
  dimension: string;
  top_k?: number;
  check?: boolean;
}

export interface CompareResponse {
  dimension: string;
  question: string;
  papers: { doc_id: string; title: string; response: QueryResponse }[];
}

export interface ChunkContext {
  chunk: Chunk;
  document: DocumentInfo;
  before: Chunk[];
  after: Chunk[];
}

export interface Filters {
  doc_ids?: string[];
  years?: number[];
  tags?: string[];
  sections?: string[];
}

export interface QueryRequest {
  question: string;
  filters?: Filters;
  top_k?: number;
  check?: boolean;
}

export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000").replace(
  /\/$/,
  "",
);

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}

/** The API rejects state-changing requests (403) unless this header is present. */
export const CSRF_HEADER = "x-scholarrag-client";

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const method = (init.method ?? "GET").toUpperCase();
  if (method !== "GET" && method !== "HEAD") {
    const headers = new Headers(init.headers);
    headers.set(CSRF_HEADER, "web");
    init = { ...init, headers };
  }
  let res: Response;
  try {
    res = await fetch(`${API_URL}${path}`, init);
  } catch {
    throw new ApiError(0, `Can't reach the ScholarRAG API at ${API_URL}. Start it with \`scholarrag serve\`.`);
  }
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = (await res.json()) as { detail?: unknown };
      if (typeof body.detail === "string") detail = body.detail;
      else if (body.detail) detail = JSON.stringify(body.detail);
    } catch {
      /* not JSON */
    }
    throw new ApiError(res.status, detail);
  }
  return (await res.json()) as T;
}

const json = (body: unknown): RequestInit => ({
  headers: { "content-type": "application/json" },
  body: JSON.stringify(body),
});

export interface UploadResult {
  status: string; // indexed | no_text_layer | duplicate | failed | linked
  document: DocumentInfo | null;
  error: string | null;
  bib_linked: Record<string, string>;
  bib_unmatched: string[];
  ocr?: boolean; // true when some PDF pages' text came from OCR
}

export const api = {
  health: () => request<{ status: string; version: string }>("/health"),
  documents: () => request<DocumentInfo[]>("/documents"),
  updateDocument: (id: string, patch: Partial<Pick<DocumentInfo, "title" | "year" | "tags" | "authors" | "venue" | "doi">>) =>
    request<DocumentInfo>(`/documents/${encodeURIComponent(id)}`, { method: "PATCH", ...json(patch) }),
  deleteDocument: (id: string) =>
    request<{ deleted: string }>(`/documents/${encodeURIComponent(id)}`, { method: "DELETE" }),
  upload: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<UploadResult>("/documents", { method: "POST", body: form });
  },
  summarize: (docId: string) =>
    request<{ papers: PaperSummary[] }>("/summarize", { method: "POST", ...json({ doc_ids: [docId] }) }),
  compare: (req: CompareRequest) => request<CompareResponse>("/compare", { method: "POST", ...json(req) }),
  rebuildIndex: () => request<{ chunks: number }>("/index/rebuild", { method: "POST" }),
  chunk: (id: string, context = 1) =>
    request<ChunkContext>(`/chunks/${encodeURIComponent(id)}?context=${context}`),
  pdfUrl: (docId: string, page?: number) =>
    `${API_URL}/documents/${encodeURIComponent(docId)}/pdf${page ? `#page=${page}` : ""}`,
};

export type StreamEvent =
  | { event: "retrieved"; data: { chunks: RetrievedChunk[] } }
  | { event: "token"; data: { text: string } }
  | { event: "checking"; data: Record<string, never> }
  | { event: "done"; data: QueryResponse }
  | { event: "error"; data: { message: string } };
