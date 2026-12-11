"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { api, type DocumentInfo } from "@/lib/api";
import { bibUploadMessage, doiUrl, formatAuthors, formatVenue, indexedMessage } from "@/lib/docs";
import { Summary, type SummaryState } from "./Summary";

const STATUS_TEXT: Record<DocumentInfo["status"], string> = {
  indexed: "Searchable",
  no_text_layer: "No text layer (scanned)",
  failed: "Failed",
};

interface UploadLine {
  name: string;
  result: string;
  ok: boolean;
}

function Row({ doc, onChanged, onDeleted }: { doc: DocumentInfo; onChanged: (d: DocumentInfo) => void; onDeleted: () => void }) {
  const [editing, setEditing] = useState(false);
  const [title, setTitle] = useState(doc.title);
  const [year, setYear] = useState(doc.year?.toString() ?? "");
  const [tags, setTags] = useState(doc.tags.join(", "));
  const [error, setError] = useState<string | null>(null);
  const [summary, setSummary] = useState<SummaryState | null>(null);
  const [summaryOpen, setSummaryOpen] = useState(false);

  async function toggleSummary() {
    if (summaryOpen) return setSummaryOpen(false);
    setSummaryOpen(true);
    if (summary && summary.status !== "error") return; // already made, or still running
    setSummary({ status: "loading" });
    try {
      const [paper] = (await api.summarize(doc.id)).papers;
      if (!paper) throw new Error("The API returned no summary.");
      setSummary({ status: "done", summary: paper });
    } catch (err) {
      setSummary({ status: "error", error: (err as Error).message });
    }
  }

  async function save(e: React.FormEvent) {
    e.preventDefault();
    setError(null);
    const y = year.trim() ? Number(year) : null;
    if (y !== null && !Number.isInteger(y)) return setError("Year must be a whole number.");
    try {
      const updated = await api.updateDocument(doc.id, {
        title: title.trim() || doc.title,
        ...(y !== null ? { year: y } : {}),
        tags: tags.split(",").map((t) => t.trim()).filter(Boolean),
      });
      onChanged(updated);
      setEditing(false);
    } catch (err) {
      setError((err as Error).message);
    }
  }

  async function remove() {
    if (!window.confirm(`Delete "${doc.title}" and its passages from the index? The source file stays on disk.`)) return;
    try {
      await api.deleteDocument(doc.id);
      onDeleted();
    } catch (err) {
      setError((err as Error).message);
    }
  }

  const authors = formatAuthors(doc.authors ?? []);
  const venue = formatVenue(doc.venue ?? null, null);  // year has its own column
  const doi = doiUrl(doc.doi ?? null);

  if (editing) {
    const formId = `edit-${doc.id}`;
    return (
      <tr className="editing">
        <td>
          <form id={formId} onSubmit={save} />
          <label className="visually-hidden" htmlFor={`${formId}-t`}>Title</label>
          <input id={`${formId}-t`} form={formId} value={title} onChange={(e) => setTitle(e.target.value)} />
          {error && <p className="field-error" role="alert">{error}</p>}
        </td>
        <td>
          <label className="visually-hidden" htmlFor={`${formId}-y`}>Year</label>
          <input id={`${formId}-y`} form={formId} inputMode="numeric" className="year" value={year} onChange={(e) => setYear(e.target.value)} />
        </td>
        <td>
          <label className="visually-hidden" htmlFor={`${formId}-g`}>Tags, comma separated</label>
          <input id={`${formId}-g`} form={formId} value={tags} placeholder="rag, thesis" onChange={(e) => setTags(e.target.value)} />
        </td>
        <td className="num">{doc.num_pages}</td>
        <td>{STATUS_TEXT[doc.status]}</td>
        <td className="actions">
          <button type="submit" form={formId}>Save</button>
          <button type="button" className="secondary" onClick={() => setEditing(false)}>Cancel</button>
        </td>
      </tr>
    );
  }

  const summaryId = `summary-${doc.id}`;
  return (
    <>
      <tr data-open={summaryOpen || undefined}>
        <td>
          <a href={api.pdfUrl(doc.id)} target="_blank" rel="noreferrer" className="doc-title">
            {doc.title}
          </a>
          {(authors || venue || doi) && (
            <span className="doc-byline">
              {authors && <span>{authors}</span>}
              {venue && <span>{venue}</span>}
              {doi && (
                <a href={doi} target="_blank" rel="noreferrer">DOI: {doc.doi}</a>
              )}
            </span>
          )}
          {doc.bibtex_key && <span className="doc-bibkey">BibTeX: {doc.bibtex_key}</span>}
          <span className="doc-id">{doc.id}</span>
          {error && <p className="field-error" role="alert">{error}</p>}
        </td>
        <td className="num">{doc.year ?? ""}</td>
        <td>{doc.tags.length ? doc.tags.join(", ") : <span className="muted">None</span>}</td>
        <td className="num">{doc.num_pages}</td>
        <td data-status={doc.status}>{STATUS_TEXT[doc.status]}</td>
        <td className="actions">
          {doc.status === "indexed" && (
            <button
              type="button"
              className="secondary"
              aria-expanded={summaryOpen}
              aria-controls={summaryOpen ? summaryId : undefined}
              onClick={toggleSummary}
            >
              {summaryOpen ? "Hide summary" : "Summarize"}
            </button>
          )}
          <button type="button" className="secondary" onClick={() => setEditing(true)}>Edit</button>
          <button type="button" className="danger" onClick={remove}>Delete</button>
        </td>
      </tr>
      {summaryOpen && summary && (
        <tr className="summary-row" id={summaryId}>
          <td colSpan={6}>
            <Summary state={summary} />
          </td>
        </tr>
      )}
    </>
  );
}

export function Library() {
  const [docs, setDocs] = useState<DocumentInfo[] | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [uploads, setUploads] = useState<UploadLine[]>([]);
  const [uploading, setUploading] = useState(false);
  const [rebuild, setRebuild] = useState<string | null>(null);
  const input = useRef<HTMLInputElement>(null);

  const load = useCallback(() => {
    api.documents().then(
      (d) => {
        setDocs(d);
        setLoadError(null);
      },
      (e: Error) => setLoadError(e.message),
    );
  }, []);
  useEffect(load, [load]);

  async function onFiles(files: FileList | null) {
    if (!files?.length) return;
    setUploading(true);
    const lines: UploadLine[] = [];
    for (const file of Array.from(files)) {
      try {
        const r = await api.upload(file);
        const result =
          r.status === "linked" ? bibUploadMessage(file.name, r) :
          r.status === "duplicate" ? "Already in the library" :
          r.status === "failed" ? `Could not read it: ${r.error}` :
          r.status === "no_text_layer" ? "Added, but it has no text layer (scanned), so it can't be searched" :
          indexedMessage(r.document?.num_chunks ?? 0, r.ocr);
        lines.push({ name: file.name, result, ok: r.status === "indexed" || r.status === "linked" || r.status === "duplicate" });
      } catch (e) {
        lines.push({ name: file.name, result: (e as Error).message, ok: false });
      }
      setUploads([...lines]);
    }
    setUploading(false);
    if (input.current) input.current.value = "";
    load();
  }

  async function onRebuild() {
    setRebuild("Rebuilding the index");
    try {
      const r = await api.rebuildIndex();
      setRebuild(`Index rebuilt: ${r.chunks} passages.`);
    } catch (e) {
      setRebuild((e as Error).message);
    }
  }

  const indexed = docs?.filter((d) => d.status === "indexed") ?? [];
  const passages = indexed.reduce((n, d) => n + d.num_chunks, 0);

  return (
    <div className="library">
      <header className="library-head">
        <div>
          <h1>Library</h1>
          {docs && (
            <p className="muted">
              {indexed.length} searchable {indexed.length === 1 ? "paper" : "papers"}, {passages} passages
            </p>
          )}
        </div>
        <div className="library-actions">
          <label className="button">
            {uploading ? "Uploading" : "Upload papers"}
            <input
              ref={input}
              type="file"
              accept="application/pdf,.pdf,.md,.markdown,.txt,.tex,.bib,text/markdown,text/plain"
              multiple
              disabled={uploading}
              className="visually-hidden"
              onChange={(e) => onFiles(e.target.files)}
            />
          </label>
          <button type="button" className="secondary" onClick={onRebuild} disabled={rebuild === "Rebuilding the index"}>
            Rebuild index
          </button>
        </div>
      </header>

      {rebuild && <p role="status" className="notice">{rebuild}</p>}
      {uploads.length > 0 && (
        <ul className="uploads" role="status">
          {uploads.map((u, i) => (
            <li key={i} data-ok={u.ok}>
              <strong>{u.name}</strong>: {u.result}
            </li>
          ))}
        </ul>
      )}

      {loadError && <p className="answer-error" role="alert">{loadError}</p>}
      {docs && docs.length === 0 && (
        <div className="empty">
          <p>No papers yet. Upload papers (PDF, Markdown, LaTeX or text) or a BibTeX file here, or add a whole folder from the terminal:</p>
          <pre><code>scholarrag ingest data/raw/</code></pre>
        </div>
      )}
      {docs && docs.length > 0 && (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th scope="col">Title</th>
                <th scope="col" className="num">Year</th>
                <th scope="col">Tags</th>
                <th scope="col" className="num">Pages</th>
                <th scope="col">Status</th>
                <th scope="col"><span className="visually-hidden">Actions</span></th>
              </tr>
            </thead>
            <tbody>
              {docs.map((d) => (
                <Row
                  key={d.id}
                  doc={d}
                  onChanged={(u) => setDocs((all) => all?.map((x) => (x.id === u.id ? u : x)) ?? null)}
                  onDeleted={() => setDocs((all) => all?.filter((x) => x.id !== d.id) ?? null)}
                />
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
