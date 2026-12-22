import { spawn } from "node:child_process";
import { once } from "node:events";
import { copyFileSync, mkdtempSync, rmSync } from "node:fs";
import { createServer, type RequestListener } from "node:http";
import type { AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import path from "node:path";
import { createInterface } from "node:readline";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StdioClientTransport } from "@modelcontextprotocol/sdk/client/stdio.js";
import { beforeAll, describe, expect, it, onTestFinished } from "vitest";
import { agyPluginTemplateDir } from "../../packages/opencode/bridge/install";
import { PendingTools } from "../../packages/opencode/bridge/pending";
import { startBridge } from "../fixtures/mcp-bridge";

type Endpoint = { url: string; token: string };
const initialize = {
  jsonrpc: "2.0",
  id: 1,
  method: "initialize",
  params: { protocolVersion: "2025-03-26", capabilities: {}, clientInfo: { name: "test", version: "1" } },
};
const initialized = { jsonrpc: "2.0", method: "notifications/initialized" };
const list = { jsonrpc: "2.0", id: 2, method: "tools/list" };
const read = { name: "read", inputSchema: { type: "object", properties: { path: { type: "string" } } } };
const unreachable = { url: "http://127.0.0.1:1/mcp", token: "test" };

let proxy: string;
beforeAll(() => {
  const standalone = mkdtempSync(path.join(tmpdir(), "agy-standalone-"));
  proxy = path.join(standalone, "bridge-proxy.mjs");
  copyFileSync(path.join(agyPluginTemplateDir(), "bridge-proxy.mjs"), proxy);
  return () => rmSync(standalone, { recursive: true, force: true });
});

function launch(endpoint?: Endpoint) {
  const env: Record<string, string> = {};
  if (endpoint) {
    env.AGY_ACP_BRIDGE_URL = endpoint.url;
    env.AGY_ACP_BRIDGE_TOKEN = endpoint.token;
  }
  return { command: process.execPath, args: [proxy], cwd: path.dirname(proxy), env, stderr: "pipe" as const };
}

async function connect(endpoint?: Endpoint) {
  const client = new Client({ name: "test", version: "1" });
  onTestFinished(() => client.close());
  await client.connect(new StdioClientTransport(launch(endpoint)));
  return client;
}

function startProxy(endpoint: Endpoint) {
  const { command, args, cwd, env } = launch(endpoint);
  const child = spawn(command, args, { cwd, env, stdio: ["pipe", "pipe", "pipe"] });
  const closed = once(child, "close").then(([code]) => code);
  const lines = createInterface({ input: child.stdout, crlfDelay: Infinity })[Symbol.asyncIterator]();
  let stderr = "";
  child.stderr.setEncoding("utf8").on("data", (chunk) => (stderr += chunk));
  onTestFinished(async () => {
    child.kill();
    await closed;
  });
  return {
    child,
    closed,
    stderr: () => stderr,
    send: (message: unknown) => child.stdin.write(`${JSON.stringify(message)}\n`),
    async reply(): Promise<unknown> {
      const line = await lines.next();
      if (line.done) throw new Error(`Proxy exited before replying: ${stderr}`);
      return JSON.parse(line.value);
    },
    async expectEnd() {
      expect((await lines.next()).done).toBe(true);
    },
  };
}

async function httpProxy(handle: RequestListener) {
  const server = createServer(handle);
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  onTestFinished(() => {
    server.closeAllConnections();
    return new Promise<void>((resolve) => server.close(() => resolve()));
  });
  const { port } = server.address() as AddressInfo;
  return startProxy({ url: `http://127.0.0.1:${port}/mcp`, token: "test" });
}

describe("standalone MCP proxy", () => {
  it("runs outside the package and returns a tool result", async () => {
    const claimed = Promise.withResolvers<string>();
    const pending = new PendingTools({ softTimeoutMs: null, onClaim: claimed.resolve });
    const { bridge } = await startBridge({ tools: [read], pending });
    const client = await connect(bridge);
    expect((await client.listTools()).tools.map((t) => t.name)).toEqual(["read"]);
    pending.expect({ callId: "t1", toolName: "read", input: { path: "a" } });
    const call = client.callTool({ name: "read", arguments: { path: "a" } });
    expect(await claimed.promise).toBe("t1");
    pending.resolve("t1", { text: "ok", isError: false });
    expect(await call).toMatchObject({ content: [{ type: "text", text: "ok" }] });
  });

  it("keeps stdout JSON-RPC only and ignores malformed input without losing the next request", async () => {
    const { bridge } = await startBridge({ tools: [read], pending: new PendingTools({ softTimeoutMs: null }) });
    const client = startProxy(bridge);
    client.send(initialize);
    client.send(initialized);
    client.send(list);
    expect(await client.reply()).toMatchObject({ jsonrpc: "2.0", id: 1 });
    expect(await client.reply()).toMatchObject({ jsonrpc: "2.0", id: 2 });
    client.send("not an object");
    client.child.stdin.write("garbage{\n\n");
    client.send({ ...list, id: 3 });
    expect(await client.reply()).toMatchObject({ jsonrpc: "2.0", id: 3 });
    expect(client.child.exitCode).toBeNull();
    client.child.stdin.end();
    expect(await client.closed).toBe(0);
    expect(client.stderr()).toContain("ignoring non-JSON input line");
    await client.expectEnd();
  });

  it("answers a pre-initialize server/discover error with the request id", async () => {
    const { bridge } = await startBridge({ tools: [read], pending: new PendingTools({ softTimeoutMs: null }) });
    const client = startProxy(bridge);
    client.send({ jsonrpc: "2.0", id: 1, method: "server/discover", params: {} });
    expect(await client.reply()).toMatchObject({ id: 1, error: expect.anything() });
    expect(client.child.exitCode).toBeNull();
  });

  it("holds a pipelined burst until initialize has completed", async () => {
    const { bridge } = await startBridge({ tools: [read], pending: new PendingTools({ softTimeoutMs: null }) });
    const client = startProxy(bridge);
    client.child.stdin.write(
      [initialize, initialized, list].map((message) => JSON.stringify(message)).join("\n") + "\n",
    );
    const first = await client.reply();
    const second = await client.reply();
    expect(first).toMatchObject({ id: 1, result: expect.anything() });
    expect(second).toMatchObject({ id: 2, result: { tools: [{ name: "read" }] } });
    expect(first).not.toHaveProperty("error");
    expect(second).not.toHaveProperty("error");
  }, 2000);

  it("claims tools in parallel and writes complete replies even when the later call finishes first", async () => {
    const claimed: string[] = [];
    const both = Promise.withResolvers<void>();
    const pending = new PendingTools({
      softTimeoutMs: null,
      onClaim: (id) => {
        claimed.push(id);
        if (claimed.length === 2) both.resolve();
      },
    });
    const { bridge } = await startBridge({ tools: [read], pending });
    const client = await connect(bridge);
    pending.expect({ callId: "c1", toolName: "read", input: { path: "a" } });
    pending.expect({ callId: "c2", toolName: "read", input: { path: "b" } });
    const first = client.callTool({ name: "read", arguments: { path: "a" } });
    const second = client.callTool({ name: "read", arguments: { path: "b" } });
    await both.promise;
    expect(claimed.sort()).toEqual(["c1", "c2"]);
    const a = `first:${"a".repeat(65536)}`;
    const b = `second:${"b".repeat(65536)}`;
    pending.resolve("c2", { text: b, isError: false });
    pending.resolve("c1", { text: a, isError: false });
    await expect(second).resolves.toMatchObject({ content: [{ type: "text", text: b }] });
    await expect(first).resolves.toMatchObject({ content: [{ type: "text", text: a }] });
  }, 2000);

  it("aborts a parked tools/call and exits cleanly within one second of stdin EOF", async () => {
    const claimed = Promise.withResolvers<string>();
    const pending = new PendingTools({ softTimeoutMs: null, onClaim: claimed.resolve });
    const { bridge } = await startBridge({ tools: [read], pending });
    const client = startProxy(bridge);
    client.send(initialize);
    await client.reply();
    pending.expect({ callId: "s1", toolName: "read", input: {} });
    client.send(initialized);
    client.send({ jsonrpc: "2.0", id: 2, method: "tools/call", params: { name: "read", arguments: {} } });
    expect(await claimed.promise).toBe("s1");
    const started = Date.now();
    client.child.stdin.end();
    expect(await client.closed).toBe(0);
    expect(Date.now() - started).toBeLessThan(1000);
    expect(client.stderr()).toBe("");
    await client.expectEnd();
  });
});

describe("HTTP forwarding", () => {
  it("preserves split UTF-8 input, SSE data lines, and batched JSON replies", async () => {
    const received: unknown[] = [];
    const client = await httpProxy(async (req, res) => {
      let body = "";
      for await (const chunk of req.setEncoding("utf8")) body += chunk;
      received.push(JSON.parse(body));
      if (received.length === 1) {
        res.writeHead(200, { "content-type": "text/event-stream; charset=utf-8" });
        res.end(': heartbeat\r\n\r\ndata: {"id":0,\r\ndata: "result":"hello"}\r\n\r\ndata: {"method":"ready"}\r\n\r\n');
      } else {
        res.writeHead(200, { "content-type": "application/json" }).end('[{"id":1,"result":1},{"id":2,"result":2}]');
      }
    });
    const input = Buffer.from('{"id":0,"method":"tools/list"}\r\n{"id":1,"method":"🌐"}\r\n');
    const split = input.indexOf("🌐") + 2;
    client.child.stdin.write(input.subarray(0, split));
    expect(await client.reply()).toEqual({ id: 0, result: "hello" });
    expect(await client.reply()).toEqual({ method: "ready" });
    client.child.stdin.write(input.subarray(split));
    expect(await client.reply()).toEqual({ id: 1, result: 1 });
    expect(await client.reply()).toEqual({ id: 2, result: 2 });
    expect(received).toEqual([
      { id: 0, method: "tools/list" },
      { id: 1, method: "🌐" },
    ]);
  });

  it("omits the old session ID on reinitialization and uses the new one for pipelined requests", async () => {
    const seen: unknown[] = [];
    const client = await httpProxy(async (req, res) => {
      let body = "";
      for await (const chunk of req.setEncoding("utf8")) body += chunk;
      const { id, method } = JSON.parse(body);
      seen.push([method, req.headers["mcp-session-id"]]);
      if (method === "initialize") res.setHeader("Mcp-Session-Id", `sid-${id}`);
      res
        .writeHead(200, { "Content-Type": "application/json" })
        .end(JSON.stringify({ jsonrpc: "2.0", id, result: {} }));
    });
    for (const id of [1, 3]) {
      client.send({ ...initialize, id });
      client.send({ ...list, id: id + 1 });
      expect(await client.reply()).toMatchObject({ id });
      expect(await client.reply()).toMatchObject({ id: id + 1 });
    }
    expect(seen).toEqual([
      ["initialize", undefined],
      ["tools/list", "sid-1"],
      ["initialize", undefined],
      ["tools/list", "sid-3"],
    ]);
  });

  it("cancels an unfinished initialization body and queued requests on EOF", async () => {
    const started = Promise.withResolvers<void>();
    const disconnected = Promise.withResolvers<void>();
    let requests = 0;
    const client = await httpProxy((req, res) => {
      requests++;
      req.resume();
      res.once("close", disconnected.resolve);
      res.writeHead(200, { "content-type": "application/json", "Mcp-Session-Id": "init" });
      res.write('{"id":1,');
      started.resolve();
    });
    client.send(initialize);
    client.send(list);
    await started.promise;
    client.child.stdin.end();
    const [exit] = await Promise.all([client.closed, disconnected.promise]);
    expect(exit).toBe(0);
    expect(requests).toBe(1);
    expect(client.stderr()).toBe("");
    await client.expectEnd();
  });

  it("exits cleanly when the client stops reading replies before closing stdin", async () => {
    const client = await httpProxy((req, res) => {
      req.resume();
      res.writeHead(200, { "content-type": "application/json" }).end('{"id":1,"result":{}}');
    });
    client.child.stdout.destroy();
    client.send(initialize);
    expect(await client.closed).toBe(0);
    expect(client.stderr()).toBe("");
  });

  it("keeps the connection usable after an HTTP error with no body", async () => {
    const client = await httpProxy((req, res) => {
      req.resume();
      res.writeHead(503).end();
    });
    for (const id of [0, "second"]) {
      client.send({ ...list, id });
      expect(await client.reply()).toEqual({
        jsonrpc: "2.0",
        id,
        error: { code: -32000, message: "OpenCode bridge returned HTTP 503" },
      });
    }
  });
});

describe("bridge failures", () => {
  it("rejects initialization when the bridge is unreachable", async () => {
    const { bridge, close } = await startBridge({ tools: [], pending: new PendingTools({ softTimeoutMs: null }) });
    await close();
    await expect(connect(bridge)).rejects.toThrow(/OpenCode bridge unreachable/);
  });

  it("rejects initialization when the environment is missing", async () => {
    await expect(connect()).rejects.toThrow(/OpenCode bridge unreachable/);
  });

  it("returns one error with the original ID and exits 1 on connection failure", async () => {
    const client = startProxy(unreachable);
    client.send({ ...list, id: 7 });
    expect(await client.closed).toBe(1);
    expect(await client.reply()).toMatchObject({
      jsonrpc: "2.0",
      id: 7,
      error: { code: -32000, message: expect.stringContaining("OpenCode bridge unreachable") },
    });
    expect(client.stderr()).toContain("OpenCode bridge unreachable");
    await client.expectEnd();
  });

  it("exits 1 on connection failure for a notification without writing a reply", async () => {
    const client = startProxy(unreachable);
    client.send(initialized);
    expect(await client.closed).toBe(1);
    await client.expectEnd();
  });

  it("reports a malformed initialize response only once and does not forward queued requests", async () => {
    let requests = 0;
    const client = await httpProxy((req, res) => {
      requests++;
      req.resume();
      res.writeHead(200, { "content-type": "application/json" }).end("{broken");
    });
    client.send({ ...initialize, id: 0 });
    client.send(initialized);
    client.send(list);
    expect(await client.closed).toBe(1);
    expect(await client.reply()).toMatchObject({ jsonrpc: "2.0", id: 0, error: { code: -32000 } });
    expect(requests).toBe(1);
    await client.expectEnd();
  });
});
