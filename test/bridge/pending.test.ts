import { afterEach, describe, expect, it, vi } from "vitest";
import { PendingTools } from "../../packages/opencode/bridge/pending";
import { CANCELLED_TEXT, MCP_SOFT_TIMEOUT_MS, STILL_RUNNING_TEXT } from "../../packages/opencode/constants";

afterEach(() => {
  vi.useRealTimers();
});

describe("PendingTools", () => {
  it("delivers late results in issue order, skipping dropped calls and reporting unknown results", () => {
    const pending = new PendingTools({ softTimeoutMs: null });
    for (const callId of ["a", "b", "c"]) {
      pending.expect({ callId, toolName: "read", input: { path: callId } });
    }
    pending.abandonById("c");
    pending.drop("b");
    pending.abandonById("a");

    const result = (toolCallId: string) => ({ toolCallId, outcome: { text: toolCallId, isError: false } });
    expect(pending.resolveBatch([result("c"), result("b"), result("a")])).toEqual([result("b")]);
    expect(pending.takeLateResults()).toEqual([
      { callId: "a", outcome: result("a").outcome },
      { callId: "c", outcome: result("c").outcome },
    ]);
    expect(pending.size).toBe(0);
  });

  it("queues an early result once when MCP rejects the call", () => {
    const onClaim = vi.fn();
    const pending = new PendingTools({ softTimeoutMs: null, onClaim });
    pending.expect({ callId: "t1", toolName: "read", input: { path: 5 } });
    pending.resolve("t1", { text: "early", isError: false });
    pending.abandon("read", { path: 5 });
    expect(onClaim).toHaveBeenCalledWith("t1");
    expect(pending.takeLateResults()).toEqual([{ callId: "t1", outcome: { text: "early", isError: false } }]);
    expect(pending.size).toBe(0);
    pending.abandon("read", { path: 5 });
    expect(onClaim).toHaveBeenCalledTimes(1);
  });

  it("does not revive a rejected call when the session closes during notification", () => {
    const pending = new PendingTools({
      softTimeoutMs: null,
      onClaim: () => pending.rejectAll(CANCELLED_TEXT),
    });
    pending.expect({ callId: "t1", toolName: "read", input: { path: 5 } });
    pending.abandon("read", { path: 5 });
    expect(pending.has("t1")).toBe(false);
    expect(pending.resolve("t1", { text: "stale", isError: false })).toBe(false);
    expect(pending.takeLateResults()).toEqual([]);
  });

  it("drop removes an unclaimed entry and leaves claimed entries untouched", async () => {
    const pending = new PendingTools({ softTimeoutMs: null });
    pending.expect({ callId: "t1", toolName: "read", input: { path: "a" } });
    pending.expect({ callId: "t2", toolName: "read", input: { path: "b" } });
    const claimed = pending.claim("read", { path: "b" });
    expect(pending.drop("t1")).toBe(true);
    expect(pending.has("t1")).toBe(false);
    expect(pending.drop("t1")).toBe(false);
    expect(pending.drop("t2")).toBe(false);
    expect(pending.abandonById("t2")).toBe(false);
    expect(pending.resolve("t2", { text: "ok", isError: false })).toBe(true);
    expect(await claimed).toEqual({ text: "ok", isError: false });
    expect(pending.takeLateResults()).toEqual([]);
  });

  it("delivers permission-only calls late without signalling an MCP claim", () => {
    const onClaim = vi.fn();
    const pending = new PendingTools({ softTimeoutMs: null, onClaim });
    pending.expect({ callId: "t1", toolName: "read", input: { path: "a" } });
    expect(pending.abandonById("t1")).toBe(true);
    expect(pending.abandonById("t1")).toBe(false);
    expect(onClaim).not.toHaveBeenCalled();
    expect(pending.resolve("t1", { text: "late", isError: false })).toBe(true);
    expect(pending.takeLateResults()).toEqual([{ callId: "t1", outcome: { text: "late", isError: false } }]);
    expect(pending.size).toBe(0);
  });

  it("abandonById moves an early result to the late results", () => {
    const pending = new PendingTools({ softTimeoutMs: null });
    pending.expect({ callId: "t1", toolName: "read", input: { path: "a" } });
    expect(pending.resolve("t1", { text: "early", isError: false })).toBe(true);
    expect(pending.abandonById("t1")).toBe(true);
    expect(pending.takeLateResults()).toEqual([{ callId: "t1", outcome: { text: "early", isError: false } }]);
    expect(pending.size).toBe(0);
  });

  it("matches exact inputs first, then falls back to the oldest unclaimed call for that tool", async () => {
    const pending = new PendingTools({ softTimeoutMs: null });
    pending.expect({ callId: "a", toolName: "read", input: { path: "1" } });
    pending.expect({ callId: "b", toolName: "read", input: { path: "2" } });
    const c2 = pending.claim("read", { path: "2" });
    const c1 = pending.claim("read", { path: "1" });
    pending.resolve("b", { text: "B", isError: false });
    pending.resolve("a", { text: "A", isError: false });
    expect((await c2).text).toBe("B");
    expect((await c1).text).toBe("A");

    pending.expect({ callId: "c", toolName: "read", input: { path: "x" } });
    pending.expect({ callId: "d", toolName: "read", input: { path: "y" } });
    const first = pending.claim("read", { path: "other" });
    const second = pending.claim("read", { path: "other2" });
    pending.resolve("c", { text: "C", isError: false });
    pending.resolve("d", { text: "D", isError: false });
    expect((await first).text).toBe("C");
    expect((await second).text).toBe("D");
  });

  it("ignores toolSummary when matching a claim", async () => {
    const pending = new PendingTools({ softTimeoutMs: null });
    pending.expect({ callId: "a", toolName: "read", input: { x: 1, path: "1" } });
    pending.expect({ callId: "b", toolName: "read", input: { path: "2" } });
    const c = pending.claim("read", { path: "2", toolSummary: "s" });
    pending.resolve("b", { text: "B", isError: false });
    expect((await c).text).toBe("B");
    const k = pending.claim("read", { path: "1", x: 1 });
    pending.resolve("a", { text: "A", isError: false });
    expect((await k).text).toBe("A");
  });

  it("canonical input equality ignores key order and handles nesting", async () => {
    const pending = new PendingTools({ softTimeoutMs: null });
    pending.expect({ callId: "b", toolName: "t", input: { a: 2 } });
    pending.expect({ callId: "a", toolName: "t", input: { a: 1, b: [{ y: 1, x: 2 }] } });
    pending.resolve("a", { text: "A", isError: false });
    pending.resolve("b", { text: "B", isError: false });
    expect((await pending.claim("t", { b: [{ x: 2, y: 1 }], a: 1 })).text).toBe("A");
    expect((await pending.claim("t", null)).text).toBe("B");
  });

  it("resolve of unknown callId returns false", () => {
    const pending = new PendingTools({ softTimeoutMs: null });
    expect(pending.resolve("zz", { text: "x", isError: false })).toBe(false);
  });

  it("waits 170 seconds before reporting that a tool is still running", async () => {
    vi.useFakeTimers();
    const pending = new PendingTools({ softTimeoutMs: MCP_SOFT_TIMEOUT_MS });
    pending.expect({ callId: "a", toolName: "read", input: {} });
    let out: unknown = null;
    void pending.claim("read", {}).then((o) => (out = o));
    await vi.advanceTimersByTimeAsync(169999);
    expect(out).toBeNull();
    await vi.advanceTimersByTimeAsync(1);
    expect(out).toEqual({ text: STILL_RUNNING_TEXT, isError: false });
  });

  it("resolve before soft timeout cancels the timer", async () => {
    vi.useFakeTimers();
    const pending = new PendingTools({ softTimeoutMs: 100 });
    pending.expect({ callId: "a", toolName: "read", input: {} });
    const p = pending.claim("read", {});
    pending.resolve("a", { text: "ok", isError: false });
    expect((await p).text).toBe("ok");
    await vi.advanceTimersByTimeAsync(200);
    expect(pending.takeLateResults()).toEqual([]);
  });

  it("does not let a previous timeout redirect a reused call ID to late delivery", async () => {
    vi.useFakeTimers();
    const pending = new PendingTools({ softTimeoutMs: 100 });
    const call = { callId: "a", toolName: "read", input: {} };
    pending.expect(call);
    const previous = pending.claim("read", {});
    pending.expect(call);
    await vi.advanceTimersByTimeAsync(100);
    expect(await previous).toEqual({ text: STILL_RUNNING_TEXT, isError: false });
    pending.resolve("a", { text: "fresh", isError: false });
    expect(await pending.claim("read", {})).toEqual({ text: "fresh", isError: false });
    expect(pending.takeLateResults()).toEqual([]);
  });

  it("rejectAll clears early resolves and unclaimed expectations", async () => {
    const pending = new PendingTools({ softTimeoutMs: null });
    pending.expect({ callId: "a", toolName: "read", input: {} });
    pending.expect({ callId: "b", toolName: "read", input: {} });
    pending.resolve("b", { text: "early", isError: false });
    pending.rejectAll(CANCELLED_TEXT);
    expect(pending.size).toBe(0);
    const r = await pending.claim("read", {});
    expect(r.isError).toBe(true);
    expect(r.text).toContain("No pending OpenCode tool call");
  });

  it("rejectAll also settles timed-out claims silently", async () => {
    const pending = new PendingTools({ softTimeoutMs: 5 });
    pending.expect({ callId: "a", toolName: "read", input: {} });
    await pending.claim("read", {});
    pending.rejectAll(CANCELLED_TEXT);
    expect(pending.resolve("a", { text: "x", isError: false })).toBe(false);
  });

  it("tracks timed-out calls for late delivery but never matches them again", async () => {
    const pending = new PendingTools({ softTimeoutMs: 5 });
    expect(pending.has("a")).toBe(false);
    pending.expect({ callId: "a", toolName: "read", input: {} });
    expect(pending.has("a")).toBe(true);
    await pending.claim("read", {});
    expect(pending.has("a")).toBe(true);
    expect(pending.drop("a")).toBe(false);
    expect(pending.abandonById("a")).toBe(false);

    pending.expect({ callId: "b", toolName: "read", input: {} });
    const claimed = pending.claim("read", {});
    expect(pending.has("b")).toBe(true);
    pending.resolve("a", { text: "late", isError: false });
    expect(pending.has("a")).toBe(false);
    pending.resolve("b", { text: "ok", isError: false });
    expect(await claimed).toEqual({ text: "ok", isError: false });
    expect(pending.has("b")).toBe(false);
    expect(pending.takeLateResults()).toEqual([{ callId: "a", outcome: { text: "late", isError: false } }]);
  });

  it("requeueLateResults prepends items ahead of newly arrived late results", async () => {
    const pending = new PendingTools({ softTimeoutMs: 5 });
    pending.expect({ callId: "t1", toolName: "read", input: { path: "1" } });
    pending.expect({ callId: "t2", toolName: "read", input: { path: "2" } });
    await Promise.all([pending.claim("read", { path: "1" }), pending.claim("read", { path: "2" })]);

    pending.resolve("t1", { text: "first", isError: false });
    const taken = pending.takeLateResults();
    expect(taken).toEqual([{ callId: "t1", outcome: { text: "first", isError: false } }]);

    pending.resolve("t2", { text: "second", isError: false });
    pending.requeueLateResults([]);
    pending.requeueLateResults(taken);

    expect(pending.takeLateResults()).toEqual([
      { callId: "t1", outcome: { text: "first", isError: false } },
      { callId: "t2", outcome: { text: "second", isError: false } },
    ]);
    expect(pending.takeLateResults()).toEqual([]);
  });
});
