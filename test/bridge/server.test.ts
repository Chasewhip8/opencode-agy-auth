import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StreamableHTTPClientTransport } from "@modelcontextprotocol/sdk/client/streamableHttp.js";
import { Server } from "@modelcontextprotocol/sdk/server/index.js";
import { CallToolResultSchema } from "@modelcontextprotocol/sdk/types.js";
import { Effect } from "effect";
import { afterEach, describe, expect, it, vi } from "vitest";
import { PendingTools } from "../../packages/opencode/bridge/pending";
import { type BridgeToolDef, McpBridge } from "../../packages/opencode/bridge/server";
import { CANCELLED_TEXT, STILL_RUNNING_TEXT, TOOL_REMOVED_TEXT } from "../../packages/opencode/constants";
import { startBridge } from "../fixtures/mcp-bridge";

const TOOLS: BridgeToolDef[] = [
  {
    name: "read",
    description: "read a file",
    inputSchema: {
      type: "object",
      properties: { path: { type: "string" } },
      required: ["path"],
      additionalProperties: false,
    },
  },
  { name: "ping", inputSchema: { type: "object" } },
];

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
const waitForClient = (bridge: McpBridge, timeoutMs: number) => Effect.runPromise(bridge.awaitClient(timeoutMs));
let cleanup: Array<() => Promise<void>> = [];

async function setup(softTimeoutMs: number | null = null, tools: BridgeToolDef[] = TOOLS) {
  const claimed = Promise.withResolvers<string>();
  const pending = new PendingTools({ softTimeoutMs, onClaim: claimed.resolve });
  const logs: string[] = [];
  const { bridge, close } = await startBridge({ tools, pending, log: (m) => logs.push(m) });
  const client = new Client({ name: "t", version: "1" });
  await client.connect(
    new StreamableHTTPClientTransport(new URL(bridge.url), {
      requestInit: { headers: { Authorization: `Bearer ${bridge.token}` } },
    }),
  );
  cleanup.push(() => client.close());
  return { pending, bridge, close, client, logs, claimed: claimed.promise };
}

function text(result: unknown): string {
  const [first] = CallToolResultSchema.parse(result).content;
  if (first?.type !== "text") throw new Error("Expected MCP text content");
  return first.text;
}

afterEach(async () => {
  vi.useRealTimers();
  for (const fn of cleanup.reverse()) await fn().catch(() => {});
  cleanup = [];
});

describe("McpBridge", () => {
  it("lists OpenCode tools with their input schemas and descriptions", async () => {
    const { bridge, client } = await setup();
    const listed = await client.listTools();
    expect(listed.tools.map((t) => t.name)).toEqual(["read", "ping"]);
    expect(listed.tools[0]).toMatchObject({ inputSchema: { required: ["path"] }, description: "read a file" });
    expect(await waitForClient(bridge, 10)).toBe(true);
  });

  it("times out if no client lists tools", async () => {
    const pending = new PendingTools({ softTimeoutMs: null });
    const { bridge } = await startBridge({ tools: TOOLS, pending });
    expect(await waitForClient(bridge, 20)).toBe(false);
  });

  it("signals readiness when the client lists tools", async () => {
    const pending = new PendingTools({ softTimeoutMs: null });
    const { bridge } = await startBridge({ tools: TOOLS, pending });
    const waiting = waitForClient(bridge, 5000);
    const client = new Client({ name: "t", version: "1" });
    await client.connect(
      new StreamableHTTPClientTransport(new URL(bridge.url), {
        requestInit: { headers: { Authorization: `Bearer ${bridge.token}` } },
      }),
    );
    cleanup.push(() => client.close());
    await client.listTools();
    expect(await waiting).toBe(true);
  });

  it("waits for the OpenCode result after an MCP claim", async () => {
    const { pending, client, claimed } = await setup();
    pending.expect({ callId: "t1", toolName: "read", input: { path: "a" } });
    let done = false;
    const p = client.callTool({ name: "read", arguments: { path: "a" } }).then((r) => {
      done = true;
      return r;
    });
    expect(await claimed).toBe("t1");
    expect(done).toBe(false);
    expect(pending.size).toBe(1);
    expect(pending.resolve("t1", { text: "ok", isError: false })).toBe(true);
    const r = await p;
    expect(text(r)).toBe("ok");
    expect(r.isError).toBeFalsy();
  });

  it("returns an OpenCode result that arrived before the MCP claim", async () => {
    const { pending, client } = await setup();
    pending.expect({ callId: "t1", toolName: "read", input: { path: "a" } });
    expect(pending.resolve("t1", { text: "early", isError: false })).toBe(true);
    const r = await client.callTool({ name: "read", arguments: { path: "a" } });
    expect(text(r)).toBe("early");
    expect(pending.size).toBe(0);
  });

  it("returns tool-result images as MCP image content", async () => {
    const { pending, client } = await setup();
    pending.expect({ callId: "t1", toolName: "read", input: { path: "a" } });
    pending.resolve("t1", { text: "shot", isError: false, images: [{ data: "AAA", mimeType: "image/png" }] });
    const r = await client.callTool({ name: "read", arguments: { path: "a" } });
    expect(r.content).toEqual([
      { type: "text", text: "shot" },
      { type: "image", data: "AAA", mimeType: "image/png" },
    ]);
  });

  it("forwards an OpenCode tool error to MCP", async () => {
    const { pending, client } = await setup();
    pending.expect({ callId: "t1", toolName: "read", input: { path: "a" } });
    pending.resolve("t1", { text: "boom", isError: true });
    const r = await client.callTool({ name: "read", arguments: { path: "a" } });
    expect(r.isError).toBe(true);
    expect(text(r)).toBe("boom");
  });

  it("rejects a claim without a pending call", async () => {
    const { client } = await setup();
    const r = await client.callTool({ name: "read", arguments: { path: "a" } });
    expect(r.isError).toBe(true);
    expect(text(r)).toContain("No pending OpenCode tool call");
  });

  it("reports the expected signature for invalid input", async () => {
    const { client } = await setup();
    const bad = await client.callTool({ name: "read", arguments: { path: 5 } });
    expect(bad.isError).toBe(true);
    expect(text(bad)).toContain("read");
    expect(text(bad)).toContain("Expected arguments: read(path: string)");
    const unknown = await client.callTool({ name: "nope", arguments: {} });
    expect(unknown.isError).toBe(true);
    expect(text(unknown)).toContain("nope");
  });

  it("appends Code Mode execute/search hint on unknown tool when execute is offered", async () => {
    const toolsWithExecute: BridgeToolDef[] = [
      ...TOOLS,
      { name: "execute", inputSchema: { type: "object", properties: { code: { type: "string" } } } },
    ];
    const { bridge, client } = await setup(null, toolsWithExecute);

    const unknown = await client.callTool({ name: "github_get_issue", arguments: {} });
    expect(unknown.isError).toBe(true);
    expect(text(unknown)).toBe(
      'Unknown OpenCode tool: github_get_issue. If this is a Code Mode tool, call "execute" and use search(...) to look up its JS path under tools.*.',
    );

    bridge.setActiveTools(new Set(["read", "ping"]));
    const afterRemoval = await client.callTool({ name: "github_get_issue", arguments: {} });
    expect(afterRemoval.isError).toBe(true);
    expect(text(afterRemoval)).toBe("Unknown OpenCode tool: github_get_issue");
  });

  it("keeps plain unknown tool message when execute is not offered", async () => {
    const { client } = await setup();

    const unknown = await client.callTool({ name: "github_get_issue", arguments: {} });
    expect(unknown.isError).toBe(true);
    expect(text(unknown)).toBe("Unknown OpenCode tool: github_get_issue");
  });

  it("delivers the OpenCode result late when MCP validation fails", async () => {
    const { pending, client } = await setup();
    pending.expect({ callId: "t1", toolName: "read", input: { path: 5 } });
    const bad = await client.callTool({ name: "read", arguments: { path: 5 } });
    expect(bad.isError).toBe(true);
    expect(text(bad)).toContain("Invalid input");
    expect(pending.resolve("t1", { text: "opencode result", isError: false })).toBe(true);
    expect(pending.takeLateResults()).toEqual([{ callId: "t1", outcome: { text: "opencode result", isError: false } }]);
    expect(pending.size).toBe(0);

    pending.expect({ callId: "t2", toolName: "read", input: { path: "b" } });
    pending.resolve("t2", { text: "fresh", isError: false });
    const ok = await client.callTool({ name: "read", arguments: { path: "b" } });
    expect(text(ok)).toBe("fresh");
  });

  it("never matches a rejected call to a later request for the same tool", async () => {
    const { pending, client } = await setup();
    pending.expect({ callId: "t1", toolName: "read", input: { path: 5 } });
    await client.callTool({ name: "read", arguments: { path: 5 } });
    const next = await client.callTool({ name: "read", arguments: { path: "c" } });
    expect(next.isError).toBe(true);
    expect(text(next)).toContain("No pending OpenCode tool call");
  });

  it("strips toolSummary before validating against a strict schema", async () => {
    const { pending, client } = await setup();
    pending.expect({ callId: "t1", toolName: "read", input: { path: "a" } });
    pending.resolve("t1", { text: "ok", isError: false });
    const r = await client.callTool({ name: "read", arguments: { path: "a", toolSummary: "x" } });
    expect(text(r)).toBe("ok");
  });

  it("tool call with no arguments is validated as empty object", async () => {
    const { pending, client } = await setup();
    pending.expect({ callId: "t1", toolName: "ping", input: {} });
    pending.resolve("t1", { text: "pong", isError: false });
    const r = await client.callTool({ name: "ping" });
    expect(text(r)).toBe("pong");
  });

  it("returns a non-error timeout notice and delivers the result once later", async () => {
    const { pending, client } = await setup(20);
    pending.expect({ callId: "t1", toolName: "read", input: { path: "a" } });
    const r = await client.callTool({ name: "read", arguments: { path: "a" } });
    expect(text(r)).toBe(STILL_RUNNING_TEXT);
    expect(r.isError).toBeFalsy();
    expect(pending.resolve("t1", { text: "late", isError: false })).toBe(true);
    expect(pending.takeLateResults()).toEqual([{ callId: "t1", outcome: { text: "late", isError: false } }]);
    expect(pending.takeLateResults()).toEqual([]);
  });

  it("replies to outstanding MCP calls with the cancellation error", async () => {
    const { pending, client, claimed } = await setup();
    pending.expect({ callId: "t1", toolName: "read", input: { path: "a" } });
    const p = client.callTool({ name: "read", arguments: { path: "a" } });
    expect(await claimed).toBe("t1");
    pending.rejectAll(CANCELLED_TEXT);
    const r = await p;
    expect(r.isError).toBe(true);
    expect(text(r)).toBe(CANCELLED_TEXT);
  });

  it("returns TOOL_REMOVED_TEXT error without parking when active tool was removed", async () => {
    const { pending, bridge, client } = await setup(null);
    bridge.setActiveTools(new Set(["read"]));
    pending.expect({ callId: "t1", toolName: "ping", input: {} });

    const removed = await client.callTool({ name: "ping", arguments: {} });
    expect(removed.isError).toBe(true);
    expect(text(removed)).toBe(TOOL_REMOVED_TEXT);

    expect(pending.resolve("t1", { text: "late", isError: false })).toBe(true);
    expect(pending.takeLateResults()).toEqual([{ callId: "t1", outcome: { text: "late", isError: false } }]);
    expect(pending.size).toBe(0);

    pending.expect({ callId: "t2", toolName: "read", input: { path: "a" } });
    pending.resolve("t2", { text: "ok", isError: false });
    const active = await client.callTool({ name: "read", arguments: { path: "a" } });
    expect(active.isError).toBeFalsy();
    expect(text(active)).toBe("ok");

    const unknown = await client.callTool({ name: "nope", arguments: {} });
    expect(unknown.isError).toBe(true);
    expect(text(unknown)).toContain("Unknown OpenCode tool: nope");

    bridge.setActiveTools(new Set(["read", "ping"]));
    pending.expect({ callId: "t3", toolName: "ping", input: {} });
    pending.resolve("t3", { text: "pong", isError: false });
    const restored = await client.callTool({ name: "ping", arguments: {} });
    expect(restored.isError).toBeFalsy();
    expect(text(restored)).toBe("pong");
  });

  it("rejects missing or incorrect bearer tokens", async () => {
    const pending = new PendingTools({ softTimeoutMs: null });
    const { bridge } = await startBridge({ tools: TOOLS, pending });
    const body = JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/list" });
    const headers = { "Content-Type": "application/json", Accept: "application/json, text/event-stream" };
    const none = await fetch(bridge.url, { method: "POST", headers, body });
    expect(none.status).toBe(401);
    const wrong = await fetch(bridge.url, {
      method: "POST",
      headers: { ...headers, Authorization: "Bearer wrong" },
      body,
    });
    expect(wrong.status).toBe(401);
    const sameLen = await fetch(bridge.url, {
      method: "POST",
      headers: { ...headers, Authorization: `Bearer ${"0".repeat(bridge.token.length)}` },
      body,
    });
    expect(sameLen.status).toBe(401);
    expect(bridge.token).toMatch(/^[0-9a-f]{64}$/);
    expect(await waitForClient(bridge, 10)).toBe(false);
  });

  it("close releases the port and is idempotent", async () => {
    const pending = new PendingTools({ softTimeoutMs: null });
    const { bridge, close } = await startBridge({ tools: TOOLS, pending });
    expect(bridge.url).toMatch(/^http:\/\/127\.0\.0\.1:\d+\/mcp$/);
    await close();
    await close();
    await expect(fetch(bridge.url, { method: "POST" })).rejects.toThrow();
  });

  it("releases the listener and outstanding waits when session startup fails", async () => {
    const pending = new PendingTools({ softTimeoutMs: null });
    let url = "";
    let waiting: Promise<boolean> | undefined;
    let claimed: ReturnType<PendingTools["claim"]> | undefined;
    const session = Effect.gen(function* () {
      const bridge = yield* McpBridge.acquire({ tools: TOOLS, pending });
      url = bridge.url;
      waiting = waitForClient(bridge, 60_000);
      pending.expect({ callId: "a", toolName: "ping", input: {} });
      claimed = pending.claim("ping", {});
      return yield* Effect.fail(new Error("session startup failed"));
    });
    await expect(Effect.runPromise(Effect.scoped(session))).rejects.toThrow("session startup failed");
    await expect(waiting).resolves.toBe(false);
    await expect(claimed).resolves.toEqual({ text: CANCELLED_TEXT, isError: true });
    expect(pending.size).toBe(0);
    await expect(fetch(url, { method: "POST" })).rejects.toThrow();
  });

  it("close immediately resolves pending waitForClient to false and clears its timer", async () => {
    const pending = new PendingTools({ softTimeoutMs: null });
    const { bridge, close } = await startBridge({ tools: TOOLS, pending });
    const setTimeoutSpy = vi.spyOn(globalThis, "setTimeout");
    const clearTimeoutSpy = vi.spyOn(globalThis, "clearTimeout");
    let waitTimer: ReturnType<typeof setTimeout> | undefined;
    try {
      const waiting = waitForClient(bridge, 60_000);
      const waitCallIdx = setTimeoutSpy.mock.calls.findIndex(([, ms]) => ms === 60_000);
      expect(waitCallIdx).toBeGreaterThanOrEqual(0);
      waitTimer = setTimeoutSpy.mock.results[waitCallIdx]!.value;

      await close();

      const result = await Promise.race([waiting, sleep(200).then(() => "hung")]);
      expect(result).toBe(false);
      expect(clearTimeoutSpy).toHaveBeenCalledWith(waitTimer);
    } finally {
      setTimeoutSpy.mockRestore();
      clearTimeoutSpy.mockRestore();
      if (waitTimer) clearTimeout(waitTimer);
    }
  });

  it("waitForClient after close immediately resolves to false without arming a timer", async () => {
    const pending = new PendingTools({ softTimeoutMs: null });
    const { bridge, close } = await startBridge({ tools: TOOLS, pending });
    await close();
    const setTimeoutSpy = vi.spyOn(globalThis, "setTimeout");
    try {
      const result = await Promise.race([waitForClient(bridge, 50), sleep(200).then(() => "hung")]);
      expect(result).toBe(false);
      expect(setTimeoutSpy.mock.calls.some(([, ms]) => ms === 50)).toBe(false);
    } finally {
      setTimeoutSpy.mockRestore();
    }
  });

  it("waitForClient returns false after close even if a client connected earlier", async () => {
    const { bridge, close, client } = await setup();
    await client.listTools();
    expect(await waitForClient(bridge, 10)).toBe(true);
    await close();
    expect(await waitForClient(bridge, 10)).toBe(false);
  });
});

describe("McpBridge resilience", () => {
  async function connect(bridge: McpBridge) {
    const client = new Client({ name: "t", version: "1" });
    await client.connect(
      new StreamableHTTPClientTransport(new URL(bridge.url), {
        requestInit: { headers: { Authorization: `Bearer ${bridge.token}` } },
      }),
    );
    cleanup.push(() => client.close());
    return client;
  }

  it("validates tools declaring JSON Schema draft 2020-12", async () => {
    const pending = new PendingTools({ softTimeoutMs: null });
    const tools: BridgeToolDef[] = [
      {
        name: "strict",
        inputSchema: {
          $schema: "https://json-schema.org/draft/2020-12/schema",
          type: "object",
          properties: { n: { type: "number" } },
          required: ["n"],
        },
      },
    ];
    const { bridge } = await startBridge({ tools, pending });
    const client = await connect(bridge);
    expect((await client.listTools()).tools.map((t) => t.name)).toEqual(["strict"]);
    const bad = await client.callTool({ name: "strict", arguments: { n: "x" } });
    expect(bad.isError).toBe(true);
    expect(text(bad)).toContain("strict");
  });

  it("logs a schema compilation failure and accepts the arguments", async () => {
    const pending = new PendingTools({ softTimeoutMs: null });
    const logs: string[] = [];
    const tools: BridgeToolDef[] = [
      { name: "weird", inputSchema: { type: "object", properties: { a: { type: "nonsense" } } } },
    ];
    const { bridge } = await startBridge({ tools, pending, log: (m) => logs.push(m) });
    expect(logs.some((l) => l.includes("weird"))).toBe(true);
    const client = await connect(bridge);
    pending.expect({ callId: "w1", toolName: "weird", input: { a: 5 } });
    pending.resolve("w1", { text: "fine", isError: false });
    const r = await client.callTool({ name: "weird", arguments: { a: 5 } });
    expect(text(r)).toBe("fine");
  });

  it("preserves pending calls when the MCP client restarts", async () => {
    const pending = new PendingTools({ softTimeoutMs: null });
    const { bridge } = await startBridge({ tools: TOOLS, pending });
    const a = new Client({ name: "a", version: "1" });
    await a.connect(
      new StreamableHTTPClientTransport(new URL(bridge.url), {
        requestInit: { headers: { Authorization: `Bearer ${bridge.token}` } },
      }),
    );
    await a.listTools();
    pending.expect({ callId: "t1", toolName: "read", input: { path: "a" } });
    const b = await connect(bridge);
    expect((await b.listTools()).tools.map((t) => t.name)).toEqual(["read", "ping"]);
    pending.resolve("t1", { text: "after-swap", isError: false });
    const r = await b.callTool({ name: "read", arguments: { path: "a" } });
    expect(text(r)).toBe("after-swap");
  });

  it("keeps the live client connected if the replacement transport cannot start", async () => {
    const { bridge, client } = await setup();
    const connect = vi.spyOn(Server.prototype, "connect").mockRejectedValueOnce(new Error("transport failed"));
    try {
      const response = await fetch(bridge.url, {
        method: "POST",
        headers: {
          Authorization: `Bearer ${bridge.token}`,
          "Content-Type": "application/json",
          Accept: "application/json, text/event-stream",
        },
        body: JSON.stringify({
          jsonrpc: "2.0",
          id: 1,
          method: "initialize",
          params: { protocolVersion: "2025-03-26", capabilities: {}, clientInfo: { name: "new", version: "1" } },
        }),
      });
      expect(response.status).toBe(500);
      expect((await client.listTools()).tools.map((tool) => tool.name)).toEqual(["read", "ping"]);
    } finally {
      connect.mockRestore();
    }
  });

  it("malformed JSON body gets 400", async () => {
    const pending = new PendingTools({ softTimeoutMs: null });
    const { bridge } = await startBridge({ tools: TOOLS, pending });
    const res = await fetch(bridge.url, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${bridge.token}`,
        "Content-Type": "application/json",
        Accept: "application/json, text/event-stream",
      },
      body: "{nope",
    });
    expect(res.status).toBe(400);
  });
});
