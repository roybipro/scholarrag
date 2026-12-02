import { API_URL, ApiError, CSRF_HEADER, type QueryRequest, type StreamEvent } from "./api";

/** Incremental parser for text/event-stream. Feed it decoded text, get complete events. */
export class SSEParser {
  private buffer = "";

  push(text: string): { event: string; data: string }[] {
    this.buffer += text.replace(/\r\n?/g, "\n");
    const out: { event: string; data: string }[] = [];
    let cut: number;
    while ((cut = this.buffer.indexOf("\n\n")) !== -1) {
      const block = this.buffer.slice(0, cut);
      this.buffer = this.buffer.slice(cut + 2);
      let event = "message";
      const data: string[] = [];
      for (const line of block.split("\n")) {
        if (line.startsWith(":")) continue; // comment / keep-alive
        const colon = line.indexOf(":");
        const field = colon === -1 ? line : line.slice(0, colon);
        const value = colon === -1 ? "" : line.slice(colon + 1).replace(/^ /, "");
        if (field === "event") event = value;
        else if (field === "data") data.push(value);
      }
      if (data.length) out.push({ event, data: data.join("\n") });
    }
    return out;
  }
}

/** POST /query/stream. EventSource only does GET, so this reads the body stream directly. */
export async function* streamQuery(
  req: QueryRequest,
  signal?: AbortSignal,
): AsyncGenerator<StreamEvent> {
  let res: Response;
  try {
    res = await fetch(`${API_URL}/query/stream`, {
      method: "POST",
      headers: { "content-type": "application/json", [CSRF_HEADER]: "web" },
      body: JSON.stringify(req),
      signal,
    });
  } catch (err) {
    if ((err as Error).name === "AbortError") throw err;
    throw new ApiError(0, `Can't reach the ScholarRAG API at ${API_URL}. Start it with \`scholarrag serve\`.`);
  }
  if (!res.ok || !res.body) throw new ApiError(res.status, `The API answered ${res.status}.`);
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  const parser = new SSEParser();
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    for (const { event, data } of parser.push(value)) {
      yield { event, data: JSON.parse(data) } as StreamEvent;
    }
  }
}
