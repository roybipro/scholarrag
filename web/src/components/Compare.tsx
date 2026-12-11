"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { api, type CompareResponse, type DocumentInfo } from "@/lib/api";
import { comparisonMarkdown, filterPapers, MAX_PAPERS, MIN_PAPERS } from "@/lib/compare";
import { CitedResponse } from "./CitedResponse";

const IDEAS = ["dataset", "evaluation metrics", "method", "main results", "limitations"];
const SHOW_FILTER_FROM = 8; // a filter box only helps once the list is long

export function Compare() {
  const [docs, setDocs] = useState<DocumentInfo[] | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [filter, setFilter] = useState("");
  const [picked, setPicked] = useState<string[]>([]);
  const [dimension, setDimension] = useState("");
  const [check, setCheck] = useState(true);
  const [running, setRunning] = useState<{ dimension: string; papers: number } | null>(null);
  const [result, setResult] = useState<CompareResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState<string | null>(null);

  useEffect(() => {
    api.documents().then(
      (d) => setDocs(d.filter((x) => x.status === "indexed")),
      (e: Error) => setLoadError(e.message),
    );
  }, []);

  const full = picked.length >= MAX_PAPERS;
  const ready = picked.length >= MIN_PAPERS && dimension.trim() !== "" && !running;

  const toggle = (id: string) =>
    setPicked((all) => (all.includes(id) ? all.filter((x) => x !== id) : [...all, id]));

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    if (!ready) return;
    setRunning({ dimension: dimension.trim(), papers: picked.length });
    setResult(null);
    setError(null);
    setCopied(null);
    try {
      setResult(await api.compare({ doc_ids: picked, dimension: dimension.trim(), check }));
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setRunning(null);
    }
  }

  async function copy() {
    if (!result) return;
    try {
      await navigator.clipboard.writeText(comparisonMarkdown(result));
      setCopied("Copied as a Markdown table.");
    } catch {
      setCopied("The browser blocked copying. Allow clipboard access and try again.");
    }
  }

  const shown = docs ? filterPapers(docs, filter) : [];
  const years = new Map(docs?.map((d) => [d.id, d.year]));

  return (
    <div className="library">
      <header className="library-head">
        <div>
          <h1>Compare papers</h1>
          <p className="muted">
            Each paper is asked about the same topic on its own, so every answer cites only that paper.
          </p>
        </div>
      </header>

      {loadError && <p className="answer-error" role="alert">{loadError}</p>}
      {docs && docs.length < MIN_PAPERS && (
        <p className="empty">
          Comparing needs at least two searchable papers. <Link href="/library">Add papers</Link> first.
        </p>
      )}

      {docs && docs.length >= MIN_PAPERS && (
        <form className="compare-form" onSubmit={submit}>
          <fieldset>
            <legend>
              Papers{" "}
              <span className="muted">
                {picked.length} selected, {MIN_PAPERS} to {MAX_PAPERS}
              </span>
            </legend>
            {docs.length >= SHOW_FILTER_FROM && (
              <input
                type="search"
                aria-label="Filter papers"
                placeholder="Filter by title, author, tag or year"
                value={filter}
                onChange={(e) => setFilter(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && e.preventDefault()}
              />
            )}
            <ul className="paper-list">
              {shown.map((d) => {
                const on = picked.includes(d.id);
                return (
                  <li key={d.id}>
                    <label>
                      <input type="checkbox" checked={on} disabled={!on && full} onChange={() => toggle(d.id)} />
                      <span>
                        {d.title}
                        {d.year && <span className="muted"> {d.year}</span>}
                      </span>
                    </label>
                  </li>
                );
              })}
              {shown.length === 0 && <li className="muted">No paper matches “{filter}”.</li>}
            </ul>
          </fieldset>
          <label className="compare-topic">
            Compare their
            <input
              value={dimension}
              maxLength={200}
              list="compare-ideas"
              placeholder="dataset"
              onChange={(e) => setDimension(e.target.value)}
            />
          </label>
          <datalist id="compare-ideas">
            {IDEAS.map((x) => (
              <option key={x} value={x} />
            ))}
          </datalist>
          <div className="composer-row">
            <label className="check">
              <input type="checkbox" checked={check} onChange={(e) => setCheck(e.target.checked)} />
              Check claims against sources
            </label>
            <button type="submit" disabled={!ready}>
              Compare
            </button>
          </div>
        </form>
      )}

      {running && (
        <p className="progress" role="status">
          Reading {running.papers} papers for “{running.dimension}”, one at a time. This can take a few minutes with a
          local model.
        </p>
      )}
      {error && <p className="answer-error" role="alert">{error}</p>}

      {result && (
        <section aria-label={`Comparison: ${result.dimension}`}>
          <div className="compare-head">
            <h2 className="question">{result.dimension}</h2>
            <div>
              <button type="button" className="secondary" onClick={copy}>
                Copy as table
              </button>
              <p className="aside" role="status">{copied}</p>
            </div>
          </div>
          {result.papers.map((p) => (
            <CitedResponse
              key={p.doc_id}
              response={p.response}
              heading={
                <h3 className="compare-paper">
                  {p.title}
                  {years.get(p.doc_id) && <span className="muted"> {years.get(p.doc_id)}</span>}
                </h3>
              }
              refusedHint={`The passages found in this paper don't cover "${result.dimension}". Other wording may find more.`}
            />
          ))}
        </section>
      )}
    </div>
  );
}
