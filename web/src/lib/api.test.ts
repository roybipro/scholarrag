import { afterEach, describe, expect, it, vi } from "vitest";
import { CSRF_HEADER, api } from "./api";
import { streamQuery } from "./sse";

function stubFetch(response: () => Response) {
  const fn = vi.fn(async (_url: string, _init?: RequestInit) => response());
  vi.stubGlobal("fetch", fn);
  return fn;
}

const jsonResponse = () =>
  new Response("{}", { status: 200, headers: { "content-type": "application/json" } });

const initOf = (fn: ReturnType<typeof stubFetch>): RequestInit => fn.mock.calls[0]?.[1] ?? {};

const headersOf = (fn: ReturnType<typeof stubFetch>) => new Headers(initOf(fn).headers);

afterEach(() => vi.unstubAllGlobals());

describe("CSRF header", () => {
  it("is sent on PATCH and keeps content-type", async () => {
    const fn = stubFetch(jsonResponse);
    await api.updateDocument("d1", { title: "T" });
    const h = headersOf(fn);
    expect(initOf(fn).method).toBe("PATCH");
    expect(h.get(CSRF_HEADER)).toBe("web");
    expect(h.get("content-type")).toBe("application/json");
  });

  it("is sent on DELETE", async () => {
    const fn = stubFetch(jsonResponse);
    await api.deleteDocument("d1");
    expect(headersOf(fn).get(CSRF_HEADER)).toBe("web");
  });

  it("is sent on POST without a content-type for FormData uploads", async () => {
    const fn = stubFetch(jsonResponse);
    await api.upload(new File(["x"], "a.pdf"));
    const h = headersOf(fn);
    expect(initOf(fn).body).toBeInstanceOf(FormData);
    expect(h.get(CSRF_HEADER)).toBe("web");
    expect(h.get("content-type")).toBeNull();
  });

  it("is sent on POST rebuildIndex", async () => {
    const fn = stubFetch(jsonResponse);
    await api.rebuildIndex();
    expect(headersOf(fn).get(CSRF_HEADER)).toBe("web");
  });

  it("is sent on POST summarize, which asks for one paper", async () => {
    const fn = stubFetch(jsonResponse);
    await api.summarize("d1");
    expect(headersOf(fn).get(CSRF_HEADER)).toBe("web");
    expect(JSON.parse(String(initOf(fn).body))).toEqual({ doc_ids: ["d1"] });
  });

  it("is sent on POST compare with the request as the body", async () => {
    const fn = stubFetch(jsonResponse);
    await api.compare({ doc_ids: ["a", "b"], dimension: "dataset", check: false });
    expect(headersOf(fn).get(CSRF_HEADER)).toBe("web");
    expect(JSON.parse(String(initOf(fn).body))).toEqual({ doc_ids: ["a", "b"], dimension: "dataset", check: false });
  });

  it("is not sent on GET", async () => {
    const fn = stubFetch(() => new Response("[]", { status: 200 }));
    await api.documents();
    expect(headersOf(fn).has(CSRF_HEADER)).toBe(false);
  });

  it("is sent by streamQuery", async () => {
    const fn = stubFetch(() => new Response("event: message\ndata: {}\n\n", { status: 200 }));
    for await (const _ev of streamQuery({ question: "q" })) {
      /* drain */
    }
    const h = headersOf(fn);
    expect(h.get(CSRF_HEADER)).toBe("web");
    expect(h.get("content-type")).toBe("application/json");
  });
});
