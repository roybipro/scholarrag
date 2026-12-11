"use client";

import { Fragment } from "react";
import { LABEL_TEXT, segment, summarise, trimPartialMarker } from "@/lib/answer";
import type { Claim } from "@/lib/api";
import type { Turn } from "./Ask";

interface Props {
  turn: Turn;
  activeN: number | null;
  onCite: (n: number) => void;
  /** Advice shown under a refusal; the default suits a question. */
  refusedHint?: string;
}

const REFUSED_HINT =
  "None of the retrieved passages answer this. Try other wording, search the whole papers, or add the paper that covers it.";

function Cite({ n, active, onCite }: { n: number; active: boolean; onCite: (n: number) => void }) {
  return (
    <sup>
      <button
        type="button"
        className="cite"
        aria-pressed={active}
        aria-label={`Show source ${n}`}
        onClick={() => onCite(n)}
      >
        {n}
      </button>
    </sup>
  );
}

function ClaimSpan({ claim, activeN, onCite }: { claim: Claim; activeN: number | null; onCite: (n: number) => void }) {
  const label = claim.label ?? "no_citation";
  return (
    <span className="claim" data-label={label} title={claim.rationale ?? LABEL_TEXT[label]}>
      {claim.text.replace(/[.!?]$/, "")}
      {claim.citations.map((n) => (
        <Cite key={n} n={n} active={activeN === n} onCite={onCite} />
      ))}
      {/[.!?]$/.test(claim.text) ? claim.text.slice(-1) : ""}
      {label !== "supported" && label !== "no_citation" && (
        <span className="visually-hidden"> ({LABEL_TEXT[label]})</span>
      )}
    </span>
  );
}

export function Answer({ turn, activeN, onCite, refusedHint = REFUSED_HINT }: Props) {
  const r = turn.response;

  if (turn.status === "error") {
    return (
      <p className="answer-error" role="alert">
        {turn.error}
      </p>
    );
  }

  if (r?.refused) {
    return (
      <div className="answer refused">
        <p>{r.answer}</p>
        <p className="aside">{refusedHint}</p>
      </div>
    );
  }

  if (r) {
    const flagged = r.claims.filter((c) => c.label === "partially_supported" || c.label === "unsupported");
    const checked = r.faithfulness !== null;
    return (
      <div className="answer">
        <p className="prose">
          {r.claims.map((c, i) => (
            <Fragment key={i}>
              {i > 0 && " "}
              <ClaimSpan claim={c} activeN={activeN} onCite={onCite} />
            </Fragment>
          ))}
        </p>
        <p className="verdict">{summarise(r.claims, checked)}</p>
        {flagged.length > 0 && (
          <details className="flagged">
            <summary>Why {flagged.length === 1 ? "one claim is" : `${flagged.length} claims are`} marked</summary>
            <ul>
              {flagged.map((c, i) => (
                <li key={i} data-label={c.label}>
                  <q>{c.text}</q> {c.rationale ?? LABEL_TEXT[c.label ?? "unsupported"]}
                </li>
              ))}
            </ul>
          </details>
        )}
        {r.invalid_citations.length > 0 && (
          <p className="aside">
            The answer also cited {r.invalid_citations.map((n) => `[${n}]`).join(", ")}, which{" "}
            {r.invalid_citations.length === 1 ? "was" : "were"} not among its sources, so{" "}
            {r.invalid_citations.length === 1 ? "that marker was" : "those markers were"} dropped.
          </p>
        )}
      </div>
    );
  }

  // Still streaming (or stopped): render the raw text with live citation markers.
  const text = trimPartialMarker(turn.text);
  if (!text) return turn.status === "stopped" ? <p className="aside">Stopped before the answer began.</p> : null;
  return (
    <div className="answer">
      <p className="prose" aria-live="polite">
        {segment(text).map((s, i) =>
          s.kind === "text" ? (
            <Fragment key={i}>{s.text}</Fragment>
          ) : (
            <Cite key={i} n={s.n} active={activeN === s.n} onCite={onCite} />
          ),
        )}
        {turn.status === "writing" && <span className="caret" aria-hidden="true" />}
      </p>
      {turn.status === "stopped" && <p className="aside">Stopped. Claims in a partial answer are not checked.</p>}
    </div>
  );
}
