"use client";

import { useState } from "react";
import type { PaperSummary } from "@/lib/api";
import { coverageNote } from "@/lib/docs";
import { Answer } from "./Answer";
import type { Turn } from "./Ask";
import { Notes } from "./Notes";

export type SummaryState =
  | { status: "loading" }
  | { status: "error"; error: string }
  | { status: "done"; summary: PaperSummary };

/** A paper's cited summary with its sources, laid out like an answer. */
export function Summary({ state }: { state: SummaryState }) {
  const [activeN, setActiveN] = useState<number | null>(null);

  if (state.status === "loading") {
    return (
      <p className="progress" role="status">
        Summarizing and checking the claims. This can take a minute with a local model.
      </p>
    );
  }
  if (state.status === "error") {
    return (
      <p className="answer-error" role="alert">
        {state.error}
      </p>
    );
  }

  const { summary } = state;
  const turn: Turn = {
    id: 0,
    question: summary.response.question,
    status: "done",
    text: summary.response.answer,
    chunks: summary.response.retrieved_chunks,
    response: summary.response,
    error: null,
    checked: summary.response.faithfulness !== null,
  };
  return (
    <div className="turn">
      <div className="turn-main">
        <Answer
          turn={turn}
          activeN={activeN}
          onCite={setActiveN}
          refusedHint="The passages read from this paper had too little usable text to summarize."
        />
        <p className="aside">{coverageNote(summary.passages_read, summary.passages_total)}</p>
      </div>
      <Notes turn={turn} activeN={activeN} onSelect={setActiveN} />
    </div>
  );
}
