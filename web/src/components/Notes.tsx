"use client";

import { useEffect, useRef, useState } from "react";
import { splitOnQuote } from "@/lib/answer";
import { api, type ChunkContext, type RetrievedChunk } from "@/lib/api";
import type { Turn } from "./Ask";

interface Props {
  turn: Turn;
  activeN: number | null;
  onSelect: (n: number) => void;
}

function where(c: { page: number; section: string | null }) {
  return c.section ? `p. ${c.page}, ${c.section}` : `p. ${c.page}`;
}

function OcrBadge({ ocr }: { ocr?: boolean }) {
  if (!ocr) return null;
  return (
    <>
      {" "}
      <span className="ocr-badge" title="Text from OCR of a scanned page; check the quote against the page">
        OCR
      </span>
    </>
  );
}

function Note({
  n,
  chunk,
  quote,
  active,
  onSelect,
}: {
  n: number;
  chunk: RetrievedChunk;
  quote: string;
  active: boolean;
  onSelect: (n: number) => void;
}) {
  const ref = useRef<HTMLElement>(null);
  const [ctx, setCtx] = useState<ChunkContext | null>(null);
  const [ctxError, setCtxError] = useState<string | null>(null);
  const [open, setOpen] = useState(false);

  useEffect(() => {
    if (active) ref.current?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }, [active]);

  async function toggleContext() {
    setOpen((o) => !o);
    if (!ctx && !ctxError) {
      try {
        setCtx(await api.chunk(chunk.chunk_id, 1));
      } catch (e) {
        setCtxError((e as Error).message);
      }
    }
  }

  const [pre, mark, post] = splitOnQuote(chunk.text, quote);
  return (
    <article ref={ref} className="note" data-active={active || undefined} id={`note-${chunk.chunk_id}`}>
      <header>
        <button type="button" className="note-n" onClick={() => onSelect(n)} aria-label={`Source ${n}`}>
          {n}
        </button>
        <div>
          <h3>{chunk.title}</h3>
          <p className="where">{where(chunk)}<OcrBadge ocr={chunk.ocr} /></p>
        </div>
      </header>
      {open && ctx?.before.map((b) => (
        <p key={b.id} className="passage context">
          {b.text}
        </p>
      ))}
      <p className="passage">
        {pre}
        {mark && <mark>{mark}</mark>}
        {post}
      </p>
      {open && ctx?.after.map((a) => (
        <p key={a.id} className="passage context">
          {a.text}
        </p>
      ))}
      {open && ctxError && <p className="aside">{ctxError}</p>}
      <p className="note-actions">
        <button type="button" className="link" onClick={toggleContext} aria-expanded={open}>
          {open ? "Hide surrounding text" : "Show surrounding text"}
        </button>
        <a href={api.pdfUrl(chunk.doc_id, chunk.page)} target="_blank" rel="noreferrer">
          Open source at page {chunk.page}
        </a>
      </p>
    </article>
  );
}

export function Notes({ turn, activeN, onSelect }: Props) {
  const r = turn.response;
  if (!turn.chunks.length) return <aside className="notes" aria-label="Sources" />;

  if (!r) {
    return (
      <aside className="notes" aria-label="Sources">
        <p className="notes-head">Reading {turn.chunks.length} passages</p>
        <ul className="reading">
          {turn.chunks.map((c) => (
            <li key={c.chunk_id}>
              {c.title}, {where(c)}<OcrBadge ocr={c.ocr} />
            </li>
          ))}
        </ul>
      </aside>
    );
  }

  const byId = new Map(r.retrieved_chunks.map((c) => [c.chunk_id, c]));
  const cited = r.citations
    .map((c) => ({ c, chunk: byId.get(c.chunk_id) }))
    .filter((x): x is { c: (typeof r.citations)[number]; chunk: RetrievedChunk } => !!x.chunk);
  const citedIds = new Set(cited.map((x) => x.chunk.chunk_id));
  const rest = r.retrieved_chunks.filter((c) => !citedIds.has(c.chunk_id));

  return (
    <aside className="notes" aria-label="Sources">
      {cited.length > 0 && <p className="notes-head">Cited passages</p>}
      {cited.map(({ c, chunk }) => (
        <Note key={c.index} n={c.index} chunk={chunk} quote={c.quote} active={activeN === c.index} onSelect={onSelect} />
      ))}
      {rest.length > 0 && (
        <details className="uncited">
          <summary>
            {rest.length} more {rest.length === 1 ? "passage was" : "passages were"} retrieved but not cited
          </summary>
          <ul className="reading">
            {rest.map((c) => (
              <li key={c.chunk_id}>
                {c.title}, {where(c)}<OcrBadge ocr={c.ocr} />
              </li>
            ))}
          </ul>
        </details>
      )}
    </aside>
  );
}
