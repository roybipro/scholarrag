"use client";

import { useState } from "react";
import type { QueryResponse } from "@/lib/api";
import { Answer } from "./Answer";
import type { Turn } from "./Ask";
import { Notes } from "./Notes";

interface Props {
  response: QueryResponse;
  refusedHint: string;
  heading?: React.ReactNode;
  footer?: React.ReactNode;
}

/** A finished, cited response beside its sources, laid out like an answer on the Ask page. */
export function CitedResponse({ response, refusedHint, heading, footer }: Props) {
  const [activeN, setActiveN] = useState<number | null>(null);
  const turn: Turn = {
    id: 0,
    question: response.question,
    status: "done",
    text: response.answer,
    chunks: response.retrieved_chunks,
    response,
    error: null,
    checked: response.faithfulness !== null,
  };
  return (
    <div className="turn">
      <div className="turn-main">
        {heading}
        <Answer turn={turn} activeN={activeN} onCite={setActiveN} refusedHint={refusedHint} />
        {footer}
      </div>
      <Notes turn={turn} activeN={activeN} onSelect={setActiveN} />
    </div>
  );
}
