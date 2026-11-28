import { describe, expect, it } from "vitest";
import { SSEParser } from "./sse";

describe("SSEParser", () => {
  it("handles events split across chunks, CRLF, comments and multi-line data", () => {
    const p = new SSEParser();
    expect(p.push('event: token\ndata: {"text":')).toEqual([]);
    expect(p.push(' "Hi"}\n\n: keep-alive\n\nevent: done\r\ndata: a\r\ndata: b\r\n\r\n')).toEqual([
      { event: "token", data: '{"text": "Hi"}' },
      { event: "done", data: "a\nb" },
    ]);
    expect(p.push("data: plain\n\n")).toEqual([{ event: "message", data: "plain" }]);
  });
});
