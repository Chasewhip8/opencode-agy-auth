import { chmodSync, existsSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import {
  type LanguageModelV3CallOptions,
  type LanguageModelV3FunctionTool,
  type LanguageModelV3Message,
  type LanguageModelV3StreamPart,
} from "@ai-sdk/provider";
import { Effect } from "effect";
import { onTestFinished, vi } from "vitest";
import { ProcessPool } from "../../packages/opencode/acp/pool";
import { PendingTools } from "../../packages/opencode/bridge/pending";
import { AgyLanguageModel } from "../../packages/opencode/model/language-model";
import type { LiveSession, SessionDependencies } from "../../packages/opencode/session/live";
import { SessionStore } from "../fixtures/session-store";
import { tempDir } from "../fixtures/temp-dir";

const fixture = path.resolve(__dirname, "../fixtures/fake-acp-agent.mjs");

export const INIT = { expect: "initialize", reply: { protocolVersion: 1 } };
export const AUTH = { expect: "authenticate", reply: {} };
export const MODELS = [{ modelId: "m1", name: "M1" }, { modelId: "claude-sonnet-4-6" }];
export const NEW = {
  expect: "session/new",
  reply: { sessionId: "s1", models: { availableModels: MODELS, currentModelId: "m1" } },
};
export const CLOSE = { expect: "session/close", reply: {} };
export const END = { stopReason: "end_turn", usage: { inputTokens: 10, outputTokens: 4, thoughtTokens: 1 } };

export function chunk(text: string, kind = "agent_message_chunk", sessionId = "s1") {
  return {
    method: "session/update",
    params: { sessionId, update: { sessionUpdate: kind, content: { type: "text", text } } },
  };
}

export const THINK_ONLY = { expect: "session/prompt", notify: [chunk("hmm", "agent_thought_chunk")], reply: END };

export function newSession(sessionId: string) {
  return { ...NEW, reply: { ...NEW.reply, sessionId } };
}

export function promptReply(text: string, sessionId = "s1") {
  return { expect: "session/prompt", notify: [chunk(text, "agent_message_chunk", sessionId)], reply: END };
}

export const PROMPT_OK = promptReply("ok");

export function readCall(toolCallId: string, path: string) {
  return { tool: "read", args: { path }, toolCallId };
}

export const READ_TOOL: LanguageModelV3FunctionTool = {
  type: "function",
  name: "read",
  description: "Read a file\nmore detail",
  inputSchema: { type: "object", properties: { path: { type: "string" } }, required: ["path"] },
};

export const assistant = (text: string): LanguageModelV3Message => ({
  role: "assistant",
  content: [{ type: "text", text }],
});
export const user = (text: string): LanguageModelV3Message => ({ role: "user", content: [{ type: "text", text }] });
export const system = (content: string): LanguageModelV3Message => ({ role: "system", content });
export const assistantCall = (id: string, input: unknown, toolName = "read"): LanguageModelV3Message => ({
  role: "assistant",
  content: [{ type: "tool-call", toolCallId: id, toolName, input }],
});
export const toolResult = (id: string, value: string, toolName = "read"): LanguageModelV3Message => ({
  role: "tool",
  content: [{ type: "tool-result", toolCallId: id, toolName, output: { type: "text", value } }],
});

export interface Received {
  kind: "recv";
  message: {
    method?: string;
    params: {
      cwd?: string;
      sessionId?: string;
      modelId?: string;
      mcpServers?: unknown[];
      prompt: Array<{ type: string; text?: string }>;
      _meta: { antigravity: { systemPrompt: { append: string } } };
    };
    result: { outcome?: unknown };
  };
}

type BridgeLog = {
  kind: "bridge";
  method: string;
  response: { result: { content?: Array<{ text?: string }>; tools?: unknown[] } };
};
type StartLog = { kind: "start"; cwd: string; argv: string[]; env: Record<string, string> };
type LogEntry = Received | BridgeLog | StartLog;

export interface Harness {
  dir: string;
  deps: SessionDependencies;
  model: AgyLanguageModel;
  entries: () => LogEntry[];
  recv: (method: string) => Received[];
  replies: () => Received[];
  bridge: (method: string) => BridgeLog[];
  starts: () => StartLog[];
}

export function sharedSessions() {
  return {
    pool: new ProcessPool<LiveSession>(),
    store: new SessionStore(path.join(tempDir("agy-lm-store-"), "s.json")),
  };
}

export function harness(
  steps: unknown[] | { runs: unknown[][] },
  o: {
    env?: NodeJS.ProcessEnv;
    deps?: Partial<SessionDependencies>;
    modelId?: string;
    pool?: ProcessPool<LiveSession>;
    store?: SessionStore;
  } = {},
): Harness {
  const dir = tempDir("agy-lm-");
  const scenario = path.join(dir, "scenario.json");
  const log = path.join(dir, "log.ndjson");
  writeFileSync(scenario, JSON.stringify(steps));
  const launcher = path.join(dir, "agy");
  writeFileSync(launcher, `#!/bin/sh\nexec "${process.execPath}" "${fixture}" "$@"\n`);
  chmodSync(launcher, 0o755);
  const pool = o.pool ?? new ProcessPool<LiveSession>();
  const deps: SessionDependencies = {
    pool,
    store: o.store ?? new SessionStore(path.join(dir, "sessions.json")),
    cwd: dir,
    env: { PATH: process.env.PATH, FAKE_ACP_SCENARIO: scenario, FAKE_ACP_LOG: log, ...o.env },
    auth: () => Effect.succeed({ method: "oauth-personal", identity: "none" }),
    ensurePlugin: vi.fn(() => Effect.succeed(launcher)),
    log: vi.fn(),
    ...o.deps,
  };
  onTestFinished(() => deps.pool.disposeAll());
  const entries = (): LogEntry[] =>
    existsSync(log)
      ? readFileSync(log, "utf8")
          .split("\n")
          .filter(Boolean)
          .map((l) => JSON.parse(l))
      : [];
  return {
    dir,
    deps,
    model: new AgyLanguageModel(o.modelId ?? "m1", deps),
    entries,
    recv: (method) => entries().filter((e): e is Received => e.kind === "recv" && e.message.method === method),
    replies: () => entries().filter((e): e is Received => e.kind === "recv" && e.message.method === undefined),
    bridge: (method) => entries().filter((e): e is BridgeLog => e.kind === "bridge" && e.method === method),
    starts: () => entries().filter((e) => e.kind === "start"),
  };
}

export function opts(
  prompt: LanguageModelV3Message[],
  extra: Partial<LanguageModelV3CallOptions> = {},
  session = "ses-1",
) {
  return {
    prompt,
    headers: session === "" ? {} : { "X-OpenCode-Session-Id": session },
    ...extra,
  } as LanguageModelV3CallOptions;
}

export const sideHeaders = (kind: string, session = "ses-1") => ({
  headers: { "X-OpenCode-Session-Id": session, "X-OpenCode-Request-Kind": kind },
});

export async function collect(
  stream: ReadableStream<LanguageModelV3StreamPart>,
  onPart?: (part: LanguageModelV3StreamPart) => void,
): Promise<LanguageModelV3StreamPart[]> {
  const parts: LanguageModelV3StreamPart[] = [];
  const reader = stream.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return parts;
    parts.push(value);
    onPart?.(value);
  }
}

export function abortOnText(
  stream: ReadableStream<LanguageModelV3StreamPart>,
  controller: AbortController,
  reason: string,
) {
  return collect(stream, (part) => {
    if (part.type === "text-delta") controller.abort(new Error(reason));
  });
}

export async function runModel(model: AgyLanguageModel, options: LanguageModelV3CallOptions) {
  return collect((await model.doStream(options)).stream);
}

export function run(h: Harness, options: LanguageModelV3CallOptions) {
  return runModel(h.model, options);
}

export async function waitFor<T>(fn: () => T | undefined | false, ms = 5000): Promise<T> {
  const deadline = Date.now() + ms;
  for (;;) {
    const v = fn();
    if (v) return v;
    if (Date.now() > deadline) throw new Error("waitFor timed out");
    await new Promise((r) => setTimeout(r, 10));
  }
}

export async function readUntilText(reader: ReadableStreamDefaultReader<LanguageModelV3StreamPart>, text?: string) {
  for (;;) {
    const { done, value } = await reader.read();
    if (done) throw new Error(`Stream ended before receiving ${text ?? "a text delta"}`);
    if (value.type === "text-delta" && (text === undefined || value.delta === text)) return;
  }
}

export function trackUnhandledRejections() {
  const unhandled: unknown[] = [];
  const onUnhandled = (reason: unknown) => unhandled.push(reason);
  process.on("unhandledRejection", onUnhandled);
  onTestFinished(() => {
    process.off("unhandledRejection", onUnhandled);
  });
  return unhandled;
}

export function trackClaims() {
  const counts = new Map<PendingTools, number>();
  const orig = PendingTools.prototype.claim;
  const spy = vi.spyOn(PendingTools.prototype, "claim").mockImplementation(function (this: PendingTools, ...args) {
    const res = orig.apply(this, args);
    counts.set(this, (counts.get(this) ?? 0) + 1);
    return res;
  });
  onTestFinished(() => spy.mockRestore());
  return (live: LiveSession, count = 1) => waitFor(() => (counts.get(live.pending) ?? 0) >= count);
}

export function at<T>(items: T[], index = 0): T {
  const item = items[index];
  if (item === undefined) throw new Error(`Expected item ${index}, got ${items.length} entries`);
  return item;
}

export async function savedRecord(h: Harness, key = "ses-1") {
  const record = await Effect.runPromise(h.deps.store.get(key));
  if (!record) throw new Error(`No session record for ${key}`);
  return record;
}

export const paramsOf = (h: Harness, method: string, index = 0) => at(h.recv(method), index).message.params;

export const textDeltas = (parts: LanguageModelV3StreamPart[]) =>
  parts.filter((p) => p.type === "text-delta").map((p) => p.delta);
export const textOf = (parts: LanguageModelV3StreamPart[]) => textDeltas(parts).join("");

export const maybeFinish = (parts: LanguageModelV3StreamPart[]) => parts.find((p) => p.type === "finish");
export function finishOf(parts: LanguageModelV3StreamPart[]) {
  const finish = maybeFinish(parts);
  if (!finish) throw new Error("Expected a finish part", { cause: parts.find((p) => p.type === "error")?.error });
  return finish;
}
export const errorsOf = (parts: LanguageModelV3StreamPart[]) =>
  parts
    .filter((p) => p.type === "error")
    .map(({ error }) => {
      if (!(error instanceof Error)) throw new Error("Expected an Error in the stream", { cause: error });
      return { error };
    });

export const promptTexts = (h: Harness) =>
  h.recv("session/prompt").map((e) => e.message.params.prompt.map((b) => b.text ?? `[${b.type}]`));
export const bridgeTexts = (h: Harness) =>
  h.bridge("tools/call").map((e) => e.response?.result?.content?.[0]?.text as string | undefined);
export const permissionReplies = (h: Harness) =>
  h
    .replies()
    .filter((e) => e.message.result?.outcome)
    .map((e) => e.message.result.outcome);
