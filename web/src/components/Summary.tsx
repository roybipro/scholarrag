"use client";

import type { PaperSummary } from "@/lib/api";
import { coverageNote } from "@/lib/docs";
import { CitedResponse } from "./CitedResponse";

export type SummaryState =
  | { status: "loading" }
  | { status: "error"; error: string }
  | { status: "done"; summary: PaperSummary };

/** A paper's cited summary with its sources. */
export function Summary({ state }: { state: SummaryState }) {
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
  return (
    <CitedResponse
      response={summary.response}
      refusedHint="The passages read from this paper had too little usable text to summarize."
      footer={<p className="aside">{coverageNote(summary.passages_read, summary.passages_total)}</p>}
    />
  );
}
