import { spawn } from "node:child_process";
import { getEventListeners } from "node:events";
import { readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { PassThrough } from "node:stream";
import { Effect, Fiber } from "effect";
import { describe, expect, it } from "vitest";
import { JsonRpcConnection, JsonRpcError } from "../../packages/opencode/acp/rpc";
import { tempDir } from "../fixtures/temp-dir";

const run = Effect.runPromise;

function setup() {
  const input = new PassThrough();
  const output = new PassThrough();
  const conn = new JsonRpcConnection(input, output);
  const written: { id?: number | string; error?: { code: number; message: string } }[] = [];
  let buf = "";
  output.on("data", (c) => {
    buf += c.toString();
    let i;
    while ((i = buf.indexOf("\n")) >= 0) {
      written.push(JSON.parse(buf.slice(0, i)));
      buf = buf.slice(i + 1);
    }
  });
  const send = (msg: unknown) => input.write(`${JSON.stringify(msg)}\n`);
  const tick = () => new Promise((r) => setTimeout(r, 10));
  return { input, output, conn, written, send, tick };
}

describe("JsonRpcConnection", () => {
  it("traces outgoing and incoming lines when a trace callback is given", async () => {
    const input = new PassThrough();
    const output = new PassThrough();
    const seen: [string, string][] = [];
    const conn = new JsonRpcConnection(input, output, (dir, line) => seen.push([dir, line]));
    const p = run(conn.request("m", { a: 1 }));
    input.write(`${JSON.stringify({ jsonrpc: "2.0", id: 1, result: 2 })}\n`);
    await expect(p).resolves.toBe(2);
    expect(seen).toEqual([
      ["out", JSON.stringify({ jsonrpc: "2.0", id: 1, method: "m", params: { a: 1 } })],
      ["in", JSON.stringify({ jsonrpc: "2.0", id: 1, result: 2 })],
    ]);
  });

  it("accepts a reply delivered during the request write", async () => {
    const { conn, output, written, send } = setup();
    output.once("data", (chunk) => {
      const { id } = JSON.parse(chunk.toString());
      send({ jsonrpc: "2.0", id, result: { ok: true } });
    });
    await expect(run(conn.request("m", { a: 1 }))).resolves.toEqual({ ok: true });
    expect(written[0]).toMatchObject({ jsonrpc: "2.0", method: "m", params: { a: 1 } });
  });

  it("rejects with JsonRpcError on error", async () => {
    const { conn, written, send, tick } = setup();
    const p = run(conn.request("m", {}));
    await tick();
    send({ jsonrpc: "2.0", id: written[0]?.id, error: { code: -5, message: "bad", data: 1 } });
    await expect(p).rejects.toBeInstanceOf(JsonRpcError);
    await expect(p).rejects.toMatchObject({ code: -5, message: "bad", data: 1 });
  });

  it("times out and ignores late reply", async () => {
    const { conn, written, send, tick } = setup();
    const p = run(conn.request("m", {}, { timeoutMs: 10 }));
    await expect(p).rejects.toThrow(/timed out/);
    expect(conn.isClosed).toBe(false);
    send({ jsonrpc: "2.0", id: written[0]?.id, result: 1 });
    await tick();
    expect(written).toHaveLength(1);
  });

  it("rejects on abort and ignores late reply", async () => {
    const { conn, written, send, tick } = setup();
    const ac = new AbortController();
    const p = run(conn.request("m", {}, { signal: ac.signal }));
    await tick();
    ac.abort();
    await expect(p).rejects.toThrow(/abort/i);
    send({ jsonrpc: "2.0", id: written[0]?.id, result: 1 });
    await tick();
    const pre = new AbortController();
    pre.abort();
    await expect(run(conn.request("m", {}, { signal: pre.signal }))).rejects.toThrow(/abort/i);
    expect(written).toHaveLength(1);
  });

  it("interrupts one pending request without disturbing the next reply or retaining abort listeners", async () => {
    const { conn, written, send } = setup();
    const { signal } = new AbortController();
    const first = Effect.runFork(conn.request("first", {}, { signal, timeoutMs: 30_000 }));
    const next = run(conn.request("next", {}, { signal }));
    expect(getEventListeners(signal, "abort")).toHaveLength(2);
    await run(Fiber.interrupt(first));
    expect(getEventListeners(signal, "abort")).toHaveLength(1);
    send({ jsonrpc: "2.0", id: written[0]?.id, result: "stale" });
    send({ jsonrpc: "2.0", id: written[1]?.id, result: "current" });
    await expect(next).resolves.toBe("current");
    expect(getEventListeners(signal, "abort")).toHaveLength(0);
  });

  it("rejects a malformed error response without hanging or closing the transport", async () => {
    const { conn, send } = setup();
    const p = run(conn.request("bad", {}));
    send({ id: 1, error: { code: "oops" } });
    await expect(p).rejects.toThrow(/Malformed JSON-RPC error/);
    expect(conn.isClosed).toBe(false);
  });

  it("rejects all outstanding replies when serialization fails synchronously", async () => {
    const { conn } = setup();
    const { signal } = new AbortController();
    const first = run(conn.request("m", {}, { signal }));
    const second = run(conn.request("n", { unsupported: 1n }, { signal }));
    await expect(first).rejects.toThrow(/BigInt/i);
    await expect(second).rejects.toThrow(/BigInt/i);
    expect(getEventListeners(signal, "abort")).toHaveLength(0);
    expect(conn.isClosed).toBe(true);
  });

  it("parses partial lines and multiple messages per chunk", async () => {
    const { conn, input, tick } = setup();
    const got: unknown[] = [];
    conn.onNotification("n", (p) => got.push(p));
    const a = JSON.stringify({ jsonrpc: "2.0", method: "n", params: 1 });
    const b = JSON.stringify({ jsonrpc: "2.0", method: "n", params: 2 });
    input.write(a.slice(0, 10));
    await tick();
    input.write(`${a.slice(10)}\n${b}\n`);
    await tick();
    expect(got).toEqual([1, 2]);
  });

  it("skips non-JSON lines", async () => {
    const { conn, input, tick } = setup();
    const got: unknown[] = [];
    conn.onNotification("n", (p) => got.push(p));
    input.write("not json\n");
    input.write(`${JSON.stringify({ jsonrpc: "2.0", method: "n", params: 3 })}\n`);
    await tick();
    expect(got).toEqual([3]);
  });

  it("unsubscribes notification handlers and ignores unhandled notifications", async () => {
    const { conn, input, tick } = setup();
    const got: unknown[] = [];
    const off = conn.onNotification("n", (p) => got.push(p));
    off();
    input.write(`${JSON.stringify({ jsonrpc: "2.0", method: "n", params: 1 })}\n`);
    input.write(`${JSON.stringify({ jsonrpc: "2.0", method: "zzz" })}\n`);
    await tick();
    expect(got).toEqual([]);
  });

  it("delivers notifications to later subscribers when one throws", () => {
    const { conn, send } = setup();
    const got: unknown[] = [];
    conn.onNotification("update", () => {
      throw new Error("faulty subscriber");
    });
    conn.onNotification("update", (value) => got.push(value));
    send({ method: "update", params: "first" });
    send({ method: "update", params: "second" });
    expect(got).toEqual(["first", "second"]);
  });

  it("answers inbound requests via handler, unknown method -32601, throwing handler -32603", async () => {
    const { conn, written, send, tick } = setup();
    conn.onRequest("ping", async (p) => ({ pong: p && typeof p === "object" && "x" in p ? p.x : null }));
    conn.onRequest("boom", () => {
      throw new Error("kaput");
    });
    send({ jsonrpc: "2.0", id: 7, method: "ping", params: { x: 1 } });
    send({ jsonrpc: "2.0", id: 8, method: "nope" });
    send({ jsonrpc: "2.0", id: 9, method: "boom" });
    await tick();
    expect(written.find((m) => m.id === 7)).toMatchObject({ result: { pong: 1 } });
    expect(written.find((m) => m.id === 8)?.error?.code).toBe(-32601);
    expect(written.find((m) => m.id === 9)?.error).toMatchObject({ code: -32603, message: "kaput" });
  });

  it("stops dispatch on close, including delayed permission replies", async () => {
    const { conn, written, send, tick } = setup();
    const calls: unknown[] = [];
    const delayed = Promise.withResolvers<string>();
    conn.onNotification("update", (params) => calls.push(params));
    conn.onRequest("permission", () => delayed.promise);
    send({ method: "permission", id: "perm" });
    conn.close();
    delayed.resolve("deny");
    send({ method: "update", params: "late" });
    send({ method: "unknown", id: "next" });
    await tick();
    expect(calls).toEqual([]);
    expect(written).toEqual([]);
  });

  it("close(err) rejects in-flight requests; later requests reject; notify is no-op", async () => {
    const { conn, written, tick } = setup();
    expect(conn.isClosed).toBe(false);
    const p = run(conn.request("m", {}));
    await tick();
    conn.close(new Error("x"));
    expect(conn.isClosed).toBe(true);
    await expect(p).rejects.toThrow("x");
    await expect(conn.closed).resolves.toBeInstanceOf(Error);
    await expect(run(conn.request("m", {}))).rejects.toThrow();
    const n = written.length;
    conn.notify("n", {});
    await tick();
    expect(written).toHaveLength(n);
  });

  it("input end and output error mark isClosed and reject pending requests", async () => {
    const { conn, input, tick } = setup();
    const p = run(conn.request("m", {}));
    await tick();
    input.end();
    await expect(conn.closed).resolves.toBeUndefined();
    expect(conn.isClosed).toBe(true);
    await expect(p).rejects.toThrow();

    const s2 = setup();
    const p2 = run(s2.conn.request("m", {}));
    await s2.tick();
    const epipe = Object.assign(new Error("write EPIPE"), { code: "EPIPE" });
    s2.output.emit("error", epipe);
    expect(s2.conn.isClosed).toBe(true);
    await expect(p2).rejects.toThrow("write EPIPE");
    await expect(s2.conn.closed).resolves.toBe(epipe);
  });

  it("notify writes a notification", async () => {
    const { conn, written, tick } = setup();
    conn.notify("n", { a: 1 });
    await tick();
    expect(written[0]).toEqual({ jsonrpc: "2.0", method: "n", params: { a: 1 } });
  });
});

describe("fake-acp-agent fixture", () => {
  it("replies to initialize and logs messages", async () => {
    const dir = tempDir("fake-acp-");
    const scenario = path.join(dir, "s.json");
    const log = path.join(dir, "log.ndjson");
    writeFileSync(scenario, JSON.stringify([{ expect: "initialize", reply: { protocolVersion: 1 } }]));
    const child = spawn(process.execPath, [path.resolve("test/fixtures/fake-acp-agent.mjs")], {
      env: { FAKE_ACP_SCENARIO: scenario, FAKE_ACP_LOG: log },
      stdio: ["pipe", "pipe", "inherit"],
    });
    const conn = new JsonRpcConnection(child.stdout, child.stdin);
    const res = await run(conn.request("initialize", { protocolVersion: 1 }, { timeoutMs: 5000 }));
    expect(res).toEqual({ protocolVersion: 1 });
    child.stdin.end();
    await new Promise((r) => child.on("close", r));
    const lines = readFileSync(log, "utf8")
      .trim()
      .split("\n")
      .map((l) => JSON.parse(l));
    expect(lines.some((l) => l.kind === "start" && l.env.GEMINI_API_KEY === "unset")).toBe(true);
    expect(lines.some((l) => l.kind === "recv" && l.message.method === "initialize")).toBe(true);
  });
});
