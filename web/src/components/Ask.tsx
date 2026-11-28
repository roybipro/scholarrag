"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { api, type QueryResponse, type RetrievedChunk } from "@/lib/api";
import { streamQuery } from "@/lib/sse";
import { Answer } from "./Answer";
import { Notes } from "./Notes";

export type TurnStatus = "retrieving" | "writing" | "checking" | "done" | "error" | "stopped";

export interface Turn {
  id: number;
  question: string;
  status: TurnStatus;
  text: string;
  chunks: RetrievedChunk[];
  response: QueryResponse | null;
  error: string | null;
  checked: boolean;
}

const SECTIONS: { value: string; label: string }[] = [
  { value: "", label: "Whole papers" },
  { value: "abstract", label: "Abstracts" },
  { value: "introduction", label: "Introductions" },
  { value: "related_work", label: "Related work" },
  { value: "method", label: "Methods" },
  { value: "experiments", label: "Experiments" },
  { value: "results", label: "Results" },
  { value: "discussion", label: "Discussion and limitations" },
  { value: "conclusion", label: "Conclusions" },
];

const STATUS_TEXT: Partial<Record<TurnStatus, string>> = {
  retrieving: "Finding passages",
  writing: "Writing the answer",
  checking: "Checking each claim against its source",
};

export function Ask() {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [question, setQuestion] = useState("");
  const [section, setSection] = useState("");
  const [check, setCheck] = useState(true);
  const [paperCount, setPaperCount] = useState<number | null>(null);
  const [active, setActive] = useState<{ turn: number; n: number } | null>(null);
  const abort = useRef<AbortController | null>(null);
  const nextId = useRef(1);

  useEffect(() => {
    api.documents().then(
      (d) => setPaperCount(d.filter((x) => x.status === "indexed").length),
      () => setPaperCount(null),
    );
  }, []);

  const busy = turns.some((t) => STATUS_TEXT[t.status] !== undefined);

  const update = (id: number, patch: Partial<Turn> | ((t: Turn) => Partial<Turn>)) =>
    setTurns((all) =>
      all.map((t) => (t.id === id ? { ...t, ...(typeof patch === "function" ? patch(t) : patch) } : t)),
    );

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    const q = question.trim();
    if (!q || busy) return;
    const id = nextId.current++;
    setTurns((all) => [
      ...all,
      { id, question: q, status: "retrieving", text: "", chunks: [], response: null, error: null, checked: check },
    ]);
    setQuestion("");
    setActive(null);
    const ctrl = new AbortController();
    abort.current = ctrl;
    try {
      const req = { question: q, check, ...(section ? { filters: { sections: [section] } } : {}) };
      for await (const ev of streamQuery(req, ctrl.signal)) {
        if (ev.event === "retrieved") update(id, { chunks: ev.data.chunks, status: "writing" });
        else if (ev.event === "token") update(id, (t) => ({ text: t.text + ev.data.text }));
        else if (ev.event === "checking") update(id, { status: "checking" });
        else if (ev.event === "done") update(id, { response: ev.data, status: "done" });
        else if (ev.event === "error") update(id, { error: ev.data.message, status: "error" });
      }
      update(id, (t) => (STATUS_TEXT[t.status] ? { status: "error", error: "The answer stream ended early." } : {}));
    } catch (err) {
      if ((err as Error).name === "AbortError") update(id, { status: "stopped" });
      else update(id, { error: (err as Error).message, status: "error" });
    } finally {
      abort.current = null;
    }
  }

  function onKeyDown(e: React.KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      e.currentTarget.form?.requestSubmit();
    }
  }

  return (
    <div className="ask">
      {turns.length === 0 && (
        <section className="intro">
          <h1>Ask your papers</h1>
          <p>
            Every sentence in an answer cites the passage it came from. Claims the sources don&rsquo;t back up are
            marked, so you know what to verify before you quote it.
          </p>
          {paperCount === 0 && (
            <p className="hint">
              Your library is empty. <Link href="/library">Add papers</Link> first.
            </p>
          )}
        </section>
      )}

      <ol className="turns">
        {turns.map((t) => {
          const activeN = active?.turn === t.id ? active.n : null;
          const select = (n: number) => setActive({ turn: t.id, n });
          return (
            <li key={t.id} className="turn" aria-busy={STATUS_TEXT[t.status] ? true : undefined}>
              <div className="turn-main">
                <h2 className="question">{t.question}</h2>
                {STATUS_TEXT[t.status] && (
                  <p className="progress" role="status">
                    {STATUS_TEXT[t.status]}
                  </p>
                )}
                <Answer turn={t} activeN={activeN} onCite={select} />
              </div>
              <Notes turn={t} activeN={activeN} onSelect={select} />
            </li>
          );
        })}
      </ol>

      <form className="composer" onSubmit={submit}>
        <label htmlFor="q" className="visually-hidden">
          Your question
        </label>
        <textarea
          id="q"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={onKeyDown}
          rows={2}
          placeholder="What do the papers say about…"
        />
        <div className="composer-row">
          <label>
            Search in{" "}
            <select value={section} onChange={(e) => setSection(e.target.value)}>
              {SECTIONS.map((s) => (
                <option key={s.value} value={s.value}>
                  {s.label}
                </option>
              ))}
            </select>
          </label>
          <label className="check">
            <input type="checkbox" checked={check} onChange={(e) => setCheck(e.target.checked)} />
            Check claims against sources
          </label>
          {busy ? (
            <button type="button" className="secondary" onClick={() => abort.current?.abort()}>
              Stop
            </button>
          ) : (
            <button type="submit" disabled={!question.trim()}>
              Ask
            </button>
          )}
        </div>
      </form>
    </div>
  );
}
