#!/usr/bin/env node
// A separate executable launched by agy, outside OpenCode's module loader.
// Keep it dependency-free and use only erasable types for Node 24 and Bun.
import readline from "node:readline";

const url = process.env.AGY_ACP_BRIDGE_URL;
const token = process.env.AGY_ACP_BRIDGE_TOKEN;
const shutdown = new AbortController();
let sessionId: string | undefined;
let failing = false;
let writeChain = Promise.resolve();
let initPending = Promise.resolve();

type Message = Record<string, unknown>;

function isMessage(value: unknown): value is Message {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function write(message: unknown) {
  const line = `${JSON.stringify(message)}\n`;
  const next = writeChain.then(
    () =>
      new Promise<void>((resolve) => {
        process.stdout.write(line, () => resolve());
      }),
  );
  writeChain = next.catch(() => {});
  return next;
}

async function fail(message: Message, reason: string) {
  if (failing) return;
  failing = true;
  const text = `OpenCode bridge unreachable: ${reason}`;
  process.stderr.write(`bridge-proxy: ${text}\n`);
  if (message && message.id !== undefined && message.id !== null) {
    await write({ jsonrpc: "2.0", id: message.id, error: { code: -32000, message: text } });
  }
  process.exit(1);
}

function parseBody(contentType: string, text: string): unknown[] {
  if (!text.trim()) return [];
  const out: unknown[] = [];
  if (contentType.includes("text/event-stream")) {
    for (const block of text.split(/\r?\n\r?\n/)) {
      const data = block
        .split(/\r?\n/)
        .filter((l) => l.startsWith("data:"))
        .map((l) => l.slice(5).trimStart())
        .join("\n");
      if (data) out.push(JSON.parse(data));
    }
    return out;
  }
  const parsed: unknown = JSON.parse(text);
  return Array.isArray(parsed) ? parsed : [parsed];
}

async function send(message: Message) {
  if (failing || shutdown.signal.aborted) return;
  if (!url || !token) return fail(message, "AGY_ACP_BRIDGE_URL or AGY_ACP_BRIDGE_TOKEN is not set");
  try {
    const headers: Record<string, string> = {
      Authorization: `Bearer ${token}`,
      "Content-Type": "application/json",
      Accept: "application/json, text/event-stream",
    };
    if (sessionId && message?.method !== "initialize") headers["Mcp-Session-Id"] = sessionId;
    const res = await fetch(url, {
      method: "POST",
      headers,
      body: JSON.stringify(message),
      signal: shutdown.signal,
    });
    const sid = res.headers.get("mcp-session-id");
    if (sid) sessionId = sid;
    const text = await res.text();
    if (shutdown.signal.aborted) return;
    for (const reply of parseBody(res.headers.get("content-type") ?? "", text)) {
      // Transport-level errors (e.g. a pre-initialize server/discover) carry id null; agy
      // drops replies it cannot correlate, so echo the request id.
      if (isMessage(reply) && reply.error && reply.id == null && message.id != null) {
        reply.id = message.id;
      }
      await write(reply);
    }
    if (!res.ok && !text.trim() && message.id !== undefined) {
      await write({
        jsonrpc: "2.0",
        id: message.id,
        error: { code: -32000, message: `OpenCode bridge returned HTTP ${res.status}` },
      });
    }
  } catch (error) {
    if (shutdown.signal.aborted) return;
    await fail(message, error instanceof Error ? error.message : String(error));
  }
}

function forward(line: string): void {
  if (!line.trim()) return;
  let message: unknown;
  try {
    message = JSON.parse(line);
  } catch {
    process.stderr.write("bridge-proxy: ignoring non-JSON input line\n");
    return;
  }
  if (!isMessage(message)) return;
  // Only initialization is a barrier. Parallel calls must be able to resolve
  // out of order while their writes to stdout stay serialized.
  const sent = initPending.then(() => send(message));
  if (message.method === "initialize") initPending = sent;
}

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on("line", forward);
rl.on("close", () => {
  shutdown.abort();
});
