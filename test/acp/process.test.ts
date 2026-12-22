import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { Effect, Exit, Fiber } from "effect";
import { afterEach, describe, expect, it, vi } from "vitest";
import { HANDOVER_TIMEOUT_MS, RPC_CONTROL_TIMEOUT_MS, SESSION_CLOSE_TIMEOUT_MS } from "../../src/acp/constants";
import {
  AgyAcpProcess,
  AgyProcessPool,
  AgyProcessPoolRegistry,
  SessionSelectionError,
  applyAgyAuthEnv,
  buildAgyEnv,
  fitPromptBlocks,
  readPackageVersion,
  type AcpPermissionRequest,
  type AgyProcessOptions,
  type PoolEntry,
} from "../../src/acp/process";
import { JsonRpcError } from "../../src/acp/rpc";

const pkgVersion: string = JSON.parse(readFileSync(path.resolve(__dirname, "../../package.json"), "utf8")).version;

const fixture = path.resolve(__dirname, "../fixtures/fake-acp-agent.mjs");
const run = Effect.runPromise;
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

const INIT = { expect: "initialize", reply: { protocolVersion: 1, agentCapabilities: { loadSession: true } } };
const AUTH = { expect: "authenticate", reply: {} };

let procs: AgyAcpProcess[] = [];

function setup(steps: unknown[], extra: Partial<AgyProcessOptions> = {}, env: NodeJS.ProcessEnv = {}) {
  const dir = mkdtempSync(path.join(os.tmpdir(), "agy-proc-"));
  const scenario = path.join(dir, "scenario.json");
  const log = path.join(dir, "log.ndjson");
  writeFileSync(scenario, JSON.stringify(steps));
  const opts: AgyProcessOptions = {
    binaryPath: process.execPath,
    args: [fixture, "acp", "--agent", "opencode"],
    cwd: dir,
    env: {
      ...process.env,
      FAKE_ACP_SCENARIO: scenario,
      FAKE_ACP_LOG: log,
      FAKE_ACP_SKIP_BRIDGE: "1",
      AGY_ACP_BRIDGE_URL: "http://127.0.0.1:1/mcp",
      AGY_ACP_BRIDGE_TOKEN: "tok",
      ...env,
    },
    ...extra,
  };
  const entries = () =>
    readFileSync(log, "utf8")
      .split("\n")
      .filter(Boolean)
      .map((l) => JSON.parse(l));
  const recv = (method: string) => entries().filter((e) => e.kind === "recv" && e.message.method === method);
  const start = async () => {
    const p = await run(AgyAcpProcess.start(opts));
    procs.push(p);
    return p;
  };
  return { opts, entries, recv, start };
}

afterEach(async () => {
  await Promise.all(procs.map((p) => p.dispose()));
  procs = [];
});

describe("readPackageVersion", () => {
  it("reads the package.json version from the current module URL", () => {
    expect(readPackageVersion()).toBe(pkgVersion);
  });

  it("skips package.json without a non-empty string version and walks up", () => {
    const root = mkdtempSync(path.join(os.tmpdir(), "agy-pkg-"));
    try {
      const child = path.join(root, "dist");
      mkdirSync(child, { recursive: true });
      writeFileSync(path.join(root, "package.json"), JSON.stringify({ version: "9.8.7" }));
      writeFileSync(path.join(child, "package.json"), JSON.stringify({ type: "module" }));
      expect(readPackageVersion(pathToFileURL(path.join(child, "index.js")).href)).toBe("9.8.7");
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it("falls back to 0.0.0 when no package.json is reachable", () => {
    const root = mkdtempSync(path.join(os.tmpdir(), "agy-nopkg-"));
    try {
      const deep = path.join(root, "a", "b", "c", "d", "e");
      mkdirSync(deep, { recursive: true });
      expect(readPackageVersion(pathToFileURL(path.join(deep, "mod.js")).href)).toBe("0.0.0");
      expect(readPackageVersion("file:///mod.js")).toBe("0.0.0");
      expect(readPackageVersion("not-a-file-url")).toBe("0.0.0");
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });
});

describe("buildAgyEnv", () => {
  const o = { bridgeUrl: "http://x", bridgeToken: "t" };
  it("sets bridge vars without mutating base", () => {
    const base = { A: "1", GOOGLE_API_KEY: "g" };
    const env = buildAgyEnv(base, { ...o, authMethod: "oauth-personal" });
    expect(env.AGY_ACP_BRIDGE_URL).toBe("http://x");
    expect(env.AGY_ACP_BRIDGE_TOKEN).toBe("t");
    expect(env.GEMINI_API_KEY).toBeUndefined();
    expect(env.AGY_ADC_AUTH).toBeUndefined();
    expect(env.A).toBe("1");
    expect(base).toEqual({ A: "1", GOOGLE_API_KEY: "g" });
  });
  it("api key replaces GOOGLE_API_KEY", () => {
    const env = buildAgyEnv({ GOOGLE_API_KEY: "g" }, { ...o, authMethod: "gemini-api-key", apiKey: "k" });
    expect(env.GEMINI_API_KEY).toBe("k");
    expect("GOOGLE_API_KEY" in env).toBe(false);
  });
  it("agent-platform sets ADC", () => {
    expect(buildAgyEnv({}, { ...o, authMethod: "agent-platform" }).AGY_ADC_AUTH).toBe("true");
  });
  it("omitted bridge fields strip inherited bridge vars without mutating base", () => {
    const base = {
      A: "1",
      AGY_ACP_BRIDGE_URL: "http://127.0.0.1:9999/mcp",
      AGY_ACP_BRIDGE_TOKEN: "inherited-tok",
    };
    const strippedBoth = buildAgyEnv(base, { authMethod: "oauth-personal" });
    expect("AGY_ACP_BRIDGE_URL" in strippedBoth).toBe(false);
    expect("AGY_ACP_BRIDGE_TOKEN" in strippedBoth).toBe(false);
    expect(strippedBoth.A).toBe("1");
    expect(base).toEqual({
      A: "1",
      AGY_ACP_BRIDGE_URL: "http://127.0.0.1:9999/mcp",
      AGY_ACP_BRIDGE_TOKEN: "inherited-tok",
    });

    const urlOnly = buildAgyEnv(base, { bridgeUrl: "http://127.0.0.1:1/mcp", authMethod: "oauth-personal" });
    expect(urlOnly.AGY_ACP_BRIDGE_URL).toBe("http://127.0.0.1:1/mcp");
    expect("AGY_ACP_BRIDGE_TOKEN" in urlOnly).toBe(false);

    const tokenOnly = buildAgyEnv(base, { bridgeToken: "fresh-tok", authMethod: "oauth-personal" });
    expect("AGY_ACP_BRIDGE_URL" in tokenOnly).toBe(false);
    expect(tokenOnly.AGY_ACP_BRIDGE_TOKEN).toBe("fresh-tok");
  });
});

describe("applyAgyAuthEnv", () => {
  it("leaves oauth-personal env untouched and does not mutate base", () => {
    const base = { A: "1", GOOGLE_API_KEY: "g" };
    const env = applyAgyAuthEnv(base, { authMethod: "oauth-personal" });
    expect(env).toEqual({ A: "1", GOOGLE_API_KEY: "g" });
    expect(env).not.toBe(base);
    expect("AGY_ACP_BRIDGE_URL" in env).toBe(false);
  });
  it("api key replaces GOOGLE_API_KEY", () => {
    const env = applyAgyAuthEnv({ GOOGLE_API_KEY: "g" }, { authMethod: "gemini-api-key", apiKey: "k" });
    expect(env.GEMINI_API_KEY).toBe("k");
    expect("GOOGLE_API_KEY" in env).toBe(false);
  });
  it("agent-platform sets ADC", () => {
    expect(applyAgyAuthEnv({}, { authMethod: "agent-platform" }).AGY_ADC_AUTH).toBe("true");
  });
});

describe("fitPromptBlocks", () => {
  const image = { type: "image" as const, data: "AQID", mimeType: "image/png" };
  const text = { type: "text" as const, text: "hi" };

  it("keeps images when the agent reports no prompt capabilities", () => {
    expect(fitPromptBlocks([text, image], undefined)).toEqual([text, image]);
  });

  it("drops images only when the agent explicitly disables them", () => {
    expect(fitPromptBlocks([image], { image: false })).toEqual([
      { type: "text", text: "[image omitted: image/png not supported by this agy version]" },
    ]);
    expect(fitPromptBlocks([image], { audio: true })).toEqual([image]);
  });
});

describe("AgyAcpProcess", () => {
  it("passes the agent arguments and bridge settings to agy", async () => {
    const t = setup([INIT]);
    await t.start();
    const start = t.entries().find((e) => e.kind === "start");
    expect(start.argv).toEqual(["acp", "--agent", "opencode"]);
    expect(start.env.AGY_ACP_BRIDGE_URL).toBe("http://127.0.0.1:1/mcp");
    expect(start.env.AGY_ACP_BRIDGE_TOKEN).toBe("set");
  });

  it("initializes without advertising filesystem or terminal access", async () => {
    const t = setup([INIT]);
    const p = await t.start();
    const init = t.recv("initialize")[0].message.params;
    expect(init.protocolVersion).toBe(1);
    expect(init.clientInfo).toEqual({ name: "opencode-agy-acp", version: pkgVersion });
    expect(init.clientInfo.version).not.toBe("0");
    expect(init.clientCapabilities).toBeDefined();
    expect(init.clientCapabilities.fs).toBeUndefined();
    expect(init.clientCapabilities.terminal).toBeUndefined();
    expect(p.initializeResult.agentCapabilities?.loadSession).toBe(true);
    expect(t.recv("authenticate")).toHaveLength(0);
  });

  it("logs process events and RPC traffic without dumping the environment", async () => {
    const file = path.join(mkdtempSync(path.join(os.tmpdir(), "agy-dbg-")), "debug.log");
    const t = setup([INIT], {}, {
      AGY_ACP_DEBUG: "1",
      AGY_ACP_DEBUG_FILE: file,
      AGY_ACP_BRIDGE_TOKEN: "sekret-tok-123",
      UNRELATED_ENV_VAR: "not-for-the-log",
    });
    const p = await t.start();
    await p.dispose();
    await p.exited;
    const text = readFileSync(file, "utf8");
    expect(text).toMatch(/ spawn pid=\d+ /);
    expect(text).toMatch(/ rpc> .*"method":"initialize"/);
    expect(text).toMatch(/ rpc< .*"protocolVersion":1/);
    expect(text).toMatch(/ exit code=/);
    expect(text).not.toContain("sekret-tok-123");
    expect(text).not.toContain("not-for-the-log");
  });

  it("writes no debug log without AGY_ACP_DEBUG", async () => {
    const file = path.join(mkdtempSync(path.join(os.tmpdir(), "agy-dbg-")), "debug.log");
    const t = setup([INIT], {}, { AGY_ACP_DEBUG: undefined, AGY_ACP_DEBUG_FILE: file });
    const p = await t.start();
    await p.dispose();
    expect(existsSync(file)).toBe(false);
  });

  it("redacts a secret written to stderr across two RPC exchanges", async () => {
    const file = path.join(mkdtempSync(path.join(os.tmpdir(), "agy-dbg-")), "debug.log");
    const t = setup(
      [
        { ...INIT, stderr: "credential=first-half" },
        { expect: "session/new", reply: { sessionId: "s" }, stderr: "-second-half\n" },
      ],
      {},
      { AGY_ACP_DEBUG: "1", AGY_ACP_DEBUG_FILE: file, GOOGLE_API_KEY: "first-half-second-half" },
    );
    const p = await t.start();
    await run(p.newSession({ cwd: "/w" }));
    await p.dispose();
    const text = readFileSync(file, "utf8");
    expect(text).toContain("stderr credential=[redacted]");
    expect(text).not.toMatch(/first-half|second-half/);
  });

  it("authenticates with the requested method", async () => {
    const t = setup([INIT, AUTH], { authMethod: "gemini-api-key" });
    await t.start();
    expect(t.recv("authenticate")[0].message.params).toEqual({ methodId: "gemini-api-key" });
  });

  it("uses oauth-personal for business accounts when agy advertises unified login", async () => {
    const initUnified = {
      expect: "initialize",
      reply: {
        protocolVersion: 1,
        authMethods: [{ id: "oauth-personal" }, { id: "gemini-api-key" }, { id: "agent-platform" }],
      },
    };
    const t = setup([initUnified, AUTH], { authMethod: "oauth-business" });
    await t.start();
    expect(t.recv("authenticate")[0].message.params).toEqual({ methodId: "oauth-personal" });
  });

  it("keeps oauth-business unless agy advertises unified login", async () => {
    const initLegacy = {
      expect: "initialize",
      reply: {
        protocolVersion: 1,
        authMethods: [{ id: "oauth-personal" }, { id: "oauth-business" }, { id: "gemini-api-key" }],
      },
    };
    const legacy = setup([initLegacy, AUTH], { authMethod: "oauth-business" });
    await legacy.start();
    expect(legacy.recv("authenticate")[0].message.params).toEqual({ methodId: "oauth-business" });

    const absent = setup([INIT, AUTH], { authMethod: "oauth-business" });
    await absent.start();
    expect(absent.recv("authenticate")[0].message.params).toEqual({ methodId: "oauth-business" });

    const empty = setup([{ expect: "initialize", reply: { protocolVersion: 1, authMethods: [] } }, AUTH], {
      authMethod: "oauth-business",
    });
    await empty.start();
    expect(empty.recv("authenticate")[0].message.params).toEqual({ methodId: "oauth-business" });

    const keyOnly = setup(
      [{ expect: "initialize", reply: { protocolVersion: 1, authMethods: [{ id: "gemini-api-key" }] } }, AUTH],
      { authMethod: "oauth-business" },
    );
    await keyOnly.start();
    expect(keyOnly.recv("authenticate")[0].message.params).toEqual({ methodId: "oauth-business" });
  });

  it("reports a missing agy executable", async () => {
    await expect(
      run(AgyAcpProcess.start({ binaryPath: "/nonexistent/agy-bin", cwd: os.tmpdir(), env: process.env })),
    ).rejects.toThrow(/ENOENT/);
  });

  it("opens a session with the system prompt and no inline MCP servers", async () => {
    const t = setup([
      INIT,
      {
        expect: "session/new",
        reply: {
          sessionId: "s1",
          models: { currentModelId: "m1", availableModels: [{ modelId: "m1", name: "M1" }, { modelId: "m2" }] },
          modes: { currentModeId: "default" },
        },
      },
    ]);
    const p = await t.start();
    const res = await run(p.newSession({ cwd: "/w", systemPromptAppend: "be nice" }));
    const sent = t.recv("session/new")[0].message.params;
    expect(sent.mcpServers).toEqual([]);
    expect(sent.cwd).toBe("/w");
    expect(sent._meta.antigravity.systemPrompt.append).toBe("be nice");
    expect(res).toEqual({
      sessionId: "s1",
      models: [{ modelId: "m1", name: "M1" }, { modelId: "m2" }],
      currentModelId: "m1",
    });
  });

  it("omits _meta without system prompt", async () => {
    const t = setup([INIT, { expect: "session/new", reply: { sessionId: "s1" } }]);
    const p = await t.start();
    const res = await run(p.newSession({ cwd: "/w" }));
    expect(t.recv("session/new")[0].message.params._meta).toBeUndefined();
    expect(res.models).toEqual([]);
  });

  it("selects the requested model and resets the session mode to default", async () => {
    const t = setup([
      INIT,
      {
        expect: "session/new",
        reply: { sessionId: "s1", models: { currentModelId: "m1", availableModels: [] }, modes: { currentModeId: "auto" } },
      },
      { expect: "session/set_model", reply: {} },
      { expect: "session/set_config_option", reply: {} },
    ]);
    const p = await t.start();
    const res = await run(p.newSession({ cwd: "/w", modelId: "claude-sonnet-4-6" }));
    expect(res).toEqual({ sessionId: "s1", models: [], currentModelId: "claude-sonnet-4-6" });
    const methods = t
      .entries()
      .filter((e) => e.kind === "recv" && e.message.method?.startsWith("session/") && e.message.method !== "session/new")
      .map((e) => [e.message.method, e.message.params]);
    expect(methods).toEqual([
      ["session/set_model", { sessionId: "s1", modelId: "claude-sonnet-4-6" }],
      ["session/set_config_option", { sessionId: "s1", configId: "mode", value: "default" }],
    ]);
  });

  it("reads mode from configOptions and skips selections when unnecessary", async () => {
    const t = setup([
      INIT,
      {
        expect: "session/new",
        reply: {
          sessionId: "s1",
          models: { currentModelId: "m1", availableModels: [] },
          configOptions: [{ id: "mode", currentValue: "default" }],
        },
      },
      {
        expect: "session/new",
        reply: { sessionId: "s2", configOptions: [{ id: "mode", currentValue: "auto" }] },
      },
      { expect: "session/set_config_option", reply: {} },
      { expect: "session/new", reply: { sessionId: "s3", configOptions: [{ id: "other" }] } },
    ]);
    const p = await t.start();
    await run(p.newSession({ cwd: "/w", modelId: "m1" }));
    expect(t.recv("session/set_model")).toHaveLength(0);
    expect(t.recv("session/set_config_option")).toHaveLength(0);
    await run(p.newSession({ cwd: "/w" }));
    expect(t.recv("session/set_config_option")).toHaveLength(1);
    await run(p.newSession({ cwd: "/w" }));
    expect(t.recv("session/set_config_option")).toHaveLength(1);
  });

  it("resumes a stored session with the same params and selections", async () => {
    const t = setup([
      INIT,
      {
        expect: "session/resume",
        reply: {
          models: { currentModelId: "m1", availableModels: [{ modelId: "m1" }] },
          modes: { currentModeId: "auto" },
        },
      },
      { expect: "session/set_model", reply: {} },
      { expect: "session/set_config_option", reply: {} },
    ]);
    const p = await t.start();
    const res = await run(p.resumeSession("old-1", { cwd: "/w", systemPromptAppend: "sys", modelId: "m2" }));
    const sent = t.recv("session/resume")[0].message.params;
    expect(sent).toEqual({
      sessionId: "old-1",
      cwd: "/w",
      mcpServers: [],
      _meta: { antigravity: { systemPrompt: { append: "sys" } } },
    });
    expect(res).toEqual({ sessionId: "old-1", models: [{ modelId: "m1" }], currentModelId: "m2" });
    expect(t.recv("session/set_model")[0].message.params).toEqual({ sessionId: "old-1", modelId: "m2" });
    expect(t.recv("session/set_config_option").map((e) => e.message.params.configId)).toEqual(["mode"]);
  });

  it("rejects when agy cannot resume the session", async () => {
    const t = setup([INIT, { expect: "session/resume", error: { code: -32602, message: "unknown session" } }]);
    const p = await t.start();
    const resume = run(p.resumeSession("gone", { cwd: "/w" }));
    await expect(resume).rejects.toBeInstanceOf(JsonRpcError);
    await expect(resume).rejects.toThrow(/unknown session/);
  });

  it.each([
    { method: "session/resume", reply: null, selection: "session/set_model" },
    { method: "session/fork", reply: { sessionId: "fork", modes: { currentModeId: "auto" } }, selection: "session/set_config_option" },
  ])("distinguishes $selection failure after successful $method from a missing session", async ({ method, reply, selection }) => {
    const error = { code: -32602, message: "invalid selection", data: { option: "denied" } };
    const t = setup([INIT, { expect: method, reply }, { expect: selection, error }]);
    const p = await t.start();
    const opened = run(method === "session/resume"
      ? p.resumeSession("old", { cwd: "/w", modelId: "x" })
      : p.forkSession("old", { cwd: "/w" }));
    await expect(opened).rejects.toBeInstanceOf(SessionSelectionError);
    await expect(opened).rejects.toMatchObject({
      code: error.code,
      message: error.message,
      cause: expect.objectContaining(error),
    });
    await expect(opened).rejects.toHaveProperty("cause", expect.any(JsonRpcError));
  });

  it("does not wrap selection failures during a fresh session", async () => {
    const t = setup([
      INIT,
      { expect: "session/new", reply: { sessionId: "s1" } },
      { expect: "session/set_model", error: { code: -32602, message: "unknown model" } },
    ]);
    const p = await t.start();
    await expect(run(p.newSession({ cwd: "/w", modelId: "x" }))).rejects.toBeInstanceOf(JsonRpcError);
  });

  it("reports supportsFork from agentCapabilities.sessionCapabilities.fork", async () => {
    const withoutFork = setup([INIT]);
    expect((await withoutFork.start()).supportsFork).toBe(false);

    const withFork = setup([
      {
        expect: "initialize",
        reply: { protocolVersion: 1, agentCapabilities: { sessionCapabilities: { fork: {} } } },
      },
    ]);
    expect((await withFork.start()).supportsFork).toBe(true);
  });

  it("forks a stored session into a new sessionId and applies selections to the fork", async () => {
    const t = setup([
      {
        expect: "initialize",
        reply: { protocolVersion: 1, agentCapabilities: { sessionCapabilities: { fork: {} } } },
      },
      {
        expect: "session/fork",
        reply: {
          sessionId: "fork-1",
          models: { currentModelId: "m1", availableModels: [{ modelId: "m1" }] },
          modes: { currentModeId: "auto" },
        },
      },
      { expect: "session/set_model", reply: {} },
      { expect: "session/set_config_option", reply: {} },
    ]);
    const p = await t.start();
    const res = await run(p.forkSession("parent-1", { cwd: "/w", systemPromptAppend: "sys", modelId: "m2" }));
    const sent = t.recv("session/fork")[0].message.params;
    expect(sent).toEqual({
      sessionId: "parent-1",
      cwd: "/w",
      mcpServers: [],
      _meta: { antigravity: { systemPrompt: { append: "sys" } } },
    });
    expect(res).toEqual({ sessionId: "fork-1", models: [{ modelId: "m1" }], currentModelId: "m2" });
    expect(t.recv("session/set_model")[0].message.params).toEqual({ sessionId: "fork-1", modelId: "m2" });
    expect(t.recv("session/set_config_option")[0].message.params).toEqual({
      sessionId: "fork-1",
      configId: "mode",
      value: "default",
    });
  });

  it("rejects when agy cannot fork the session or returns no sessionId", async () => {
    const t = setup([
      INIT,
      { expect: "session/fork", error: { code: -32002, message: "session not found" } },
      { expect: "session/fork", reply: {} },
    ]);
    const p = await t.start();
    await expect(run(p.forkSession("gone", { cwd: "/w" }))).rejects.toThrow(/session not found/);
    await expect(run(p.forkSession("empty", { cwd: "/w" }))).rejects.toThrow(/no sessionId/);
  });

  it("times out when agy does not initialize", async () => {
    const t = setup([{ expect: "initialize" }], { startupTimeoutMs: 50 });
    await expect(run(AgyAcpProcess.start(t.opts))).rejects.toThrow(/did not start within/);
  });

  it("interrupts a pending handshake and reaps the child before returning to the caller", async () => {
    const file = path.join(mkdtempSync(path.join(os.tmpdir(), "agy-dbg-")), "debug.log");
    const t = setup(
      [INIT, { expect: "authenticate" }],
      { authMethod: "oauth-personal", startupTimeoutMs: 10_000 },
      { AGY_ACP_DEBUG: "1", AGY_ACP_DEBUG_FILE: file },
    );
    const start = Effect.acquireRelease(AgyAcpProcess.start(t.opts), (p) => Effect.promise(() => p.dispose()));
    const fiber = Effect.runFork(Effect.scoped(start));
    try {
      await vi.waitFor(() => expect(t.recv("authenticate")).toHaveLength(1));
    } finally {
      await run(Fiber.interrupt(fiber));
    }
    expect(Exit.hasInterrupts(await run(Fiber.await(fiber)))).toBe(true);
    expect(readFileSync(file, "utf8")).toContain(" exit code=");
  });

  it("starts lazily with an independent process scope on each execution", async () => {
    const file = path.join(mkdtempSync(path.join(os.tmpdir(), "agy-dbg-")), "debug.log");
    const t = setup(
      [INIT, { expect: "session/new", reply: { sessionId: "active" } }],
      {},
      { AGY_ACP_DEBUG: "1", AGY_ACP_DEBUG_FILE: file },
    );
    const start = AgyAcpProcess.start(t.opts);
    expect(existsSync(file)).toBe(false);
    const first = await run(start);
    procs.push(first);
    const second = await run(start);
    procs.push(second);
    await first.dispose();
    await expect(run(second.newSession({ cwd: "/w" }))).resolves.toMatchObject({ sessionId: "active" });
  });

  it("closes the spawned process before reporting a failed handshake", async () => {
    const file = path.join(mkdtempSync(path.join(os.tmpdir(), "agy-dbg-")), "debug.log");
    const t = setup(
      [INIT, { expect: "authenticate", error: { code: -32000, message: "auth failed" } }],
      { authMethod: "oauth-personal" },
      { AGY_ACP_DEBUG: "1", AGY_ACP_DEBUG_FILE: file },
    );
    await expect(t.start()).rejects.toBeInstanceOf(JsonRpcError);
    expect(readFileSync(file, "utf8")).toContain(" exit code=");
  });

  it("rejects malformed session IDs and prompt results without poisoning the connection", async () => {
    const t = setup([
      INIT,
      { expect: "session/new", reply: { sessionId: 123 } },
      { expect: "session/new", reply: { sessionId: "ok" } },
      { expect: "session/prompt", reply: { stopReason: 123 } },
      { expect: "session/prompt", reply: { stopReason: "end_turn", usage: { inputTokens: 3, outputTokens: "bad" } } },
    ]);
    const p = await t.start();
    await expect(run(p.newSession({ cwd: "/w" }))).rejects.toThrow(/no sessionId/);
    const { sessionId } = await run(p.newSession({ cwd: "/w" }));
    await expect(run(p.prompt(sessionId, []))).rejects.toThrow(/stopReason/);
    await expect(run(p.prompt(sessionId, []))).resolves.toEqual({ stopReason: "end_turn", usage: { inputTokens: 3 } });
  });

  it("postpones idle shutdown on activity", async () => {
    const t = setup([INIT], { idleTimeoutMs: 300 });
    const p = await t.start();
    await sleep(200);
    p.touch();
    const early = await Promise.race([p.exited.then(() => "exited"), sleep(200).then(() => "alive")]);
    expect(early).toBe("alive");
    const exit = await p.exited;
    expect(typeof exit.stderrTail).toBe("string");
  });

  it("keeps the process alive during a prompt", async () => {
    const t = setup(
      [INIT, { expect: "session/prompt", delayMs: 400, reply: { stopReason: "end_turn", usage: { inputTokens: 3 } } }],
      { idleTimeoutMs: 100 },
    );
    const p = await t.start();
    const res = await run(p.prompt("s1", [{ type: "text", text: "hi" }]));
    expect(res).toEqual({ stopReason: "end_turn", usage: { inputTokens: 3 } });
    expect(t.recv("session/prompt")[0].message.params).toEqual({
      sessionId: "s1",
      prompt: [{ type: "text", text: "hi" }],
    });
  });

  it("releases the idle guard when an unanswered prompt is interrupted", async () => {
    const t = setup([INIT, { expect: "session/prompt" }], { idleTimeoutMs: 150 });
    const p = await t.start();
    const fiber = Effect.runFork(p.prompt("s", []));
    await vi.waitFor(() => expect(t.recv("session/prompt")).toHaveLength(1));
    await run(Fiber.interrupt(fiber));
    expect(p.connectionClosed).toBe(false);
    await expect(p.exited).resolves.toMatchObject({ signal: "SIGTERM" });
  });

  it("sends media blocks the agent advertises in promptCapabilities", async () => {
    const t = setup([
      {
        expect: "initialize",
        reply: {
          protocolVersion: 1,
          agentCapabilities: { promptCapabilities: { image: true, audio: true, embeddedContext: true } },
        },
      },
      { expect: "session/prompt", reply: { stopReason: "end_turn" } },
    ]);
    const p = await t.start();
    const blocks = [
      { type: "audio" as const, data: "AQID", mimeType: "audio/wav" },
      { type: "resource" as const, resource: { uri: "file:///attachments/a.pdf", mimeType: "application/pdf", blob: "AA" } },
    ];
    await run(p.prompt("s1", blocks));
    expect(t.recv("session/prompt")[0].message.params.prompt).toEqual(blocks);
  });

  it("keeps images but replaces audio and files with notes when capabilities are missing", async () => {
    const t = setup([INIT, { expect: "session/prompt", reply: { stopReason: "end_turn" } }]);
    const p = await t.start();
    await run(p.prompt("s1", [
      { type: "image", data: "AQID", mimeType: "image/png" },
      { type: "audio", data: "AQID", mimeType: "audio/wav" },
      { type: "resource", resource: { uri: "file:///attachments/a.pdf", mimeType: "application/pdf", blob: "AA" } },
    ]));
    expect(t.recv("session/prompt")[0].message.params.prompt).toEqual([
      { type: "image", data: "AQID", mimeType: "image/png" },
      { type: "text", text: "[audio omitted: audio/wav not supported by this agy version]" },
      { type: "text", text: "[file omitted: application/pdf not supported by this agy version]" },
    ]);
  });

  it("rejects a pending prompt with stderr and the exit code", async () => {
    const t = setup([INIT, { expect: "session/prompt", stderr: "boom", exit: 3 }]);
    const p = await t.start();
    await expect(run(p.prompt("s1", []))).rejects.toThrow(/code 3.*boom/);
    const exit = await p.exited;
    expect(exit.code).toBe(3);
    expect(exit.stderrTail).toContain("boom");
  });

  it("routes updates to other subscribers even when one throws", async () => {
    const update = (sid: string, text: string) => ({
      method: "session/update",
      params: { sessionId: sid, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text } } },
    });
    const t = setup([
      INIT,
      {
        expect: "session/prompt",
        notify: [update("a", "1"), update("b", "x"), update("a", "2")],
        reply: { stopReason: "end_turn" },
      },
      { expect: "session/prompt", notify: [update("a", "3")], reply: { stopReason: "end_turn" } },
    ]);
    const p = await t.start();
    const got: unknown[] = [];
    p.onUpdate("a", () => {
      throw new Error("faulty");
    });
    const off = p.onUpdate("a", (u) => {
      if (u.sessionUpdate === "agent_message_chunk") got.push(u.content.text);
    });
    await run(p.prompt("a", []));
    expect(got).toEqual(["1", "2"]);
    off();
    await run(p.prompt("a", []));
    expect(got).toEqual(["1", "2"]);
  });

  it("sends cancel as a notification and tolerates an already closed session", async () => {
    const t = setup([
      INIT,
      { expect: "session/close", reply: {} },
      { expect: "session/close", error: { code: -1, message: "gone" } },
    ]);
    const p = await t.start();
    p.cancel("s1");
    await run(p.closeSession("s1"));
    await run(p.closeSession("s1"));
    const cancel = t.recv("session/cancel")[0].message;
    expect(cancel.id).toBeUndefined();
    expect(cancel.params).toEqual({ sessionId: "s1" });
    expect(t.recv("session/close")).toHaveLength(2);
  });

  it("exports default RPC control and session close timeout constants", () => {
    expect(RPC_CONTROL_TIMEOUT_MS).toBe(30_000);
    expect(SESSION_CLOSE_TIMEOUT_MS).toBe(5_000);
  });

  it("times out session/new after controlTimeoutMs", async () => {
    const t = setup([INIT, { expect: "session/new" }], { controlTimeoutMs: 50 });
    const p = await t.start();
    expect(p.connectionClosed).toBe(false);
    const result = await Promise.race([
      run(p.newSession({ cwd: "/w" })).then(
        () => "resolved",
        (err: Error) => err.message,
      ),
      sleep(300).then(() => "hung"),
    ]);
    expect(result).toMatch(/session\/new timed out after 50ms/);
    expect(p.connectionClosed).toBe(false);
    await p.dispose();
    expect(p.connectionClosed).toBe(true);
  });

  it("times out session/resume after controlTimeoutMs", async () => {
    const t = setup([INIT, { expect: "session/resume" }], { controlTimeoutMs: 50 });
    const p = await t.start();
    const result = await Promise.race([
      run(p.resumeSession("s1", { cwd: "/w" })).then(
        () => "resolved",
        (err: Error) => err.message,
      ),
      sleep(300).then(() => "hung"),
    ]);
    expect(result).toMatch(/session\/resume timed out after 50ms/);
  });

  it("times out session/set_model after controlTimeoutMs", async () => {
    const t = setup(
      [
        INIT,
        { expect: "session/new", reply: { sessionId: "s1", models: { currentModelId: "m1", availableModels: [] } } },
        { expect: "session/set_model" },
      ],
      { controlTimeoutMs: 50 },
    );
    const p = await t.start();
    const result = await Promise.race([
      run(p.newSession({ cwd: "/w", modelId: "m2" })).then(
        () => "resolved",
        (err: Error) => err.message,
      ),
      sleep(300).then(() => "hung"),
    ]);
    expect(result).toMatch(/session\/set_model timed out after 50ms/);
  });

  it("setModel sends session/set_model and enforces controlTimeoutMs", async () => {
    const t = setup(
      [
        INIT,
        { expect: "session/set_model", reply: {} },
        { expect: "session/set_model" },
      ],
      { controlTimeoutMs: 50 },
    );
    const p = await t.start();
    await run(p.setModel("s1", "claude-sonnet-4-6"));
    expect(t.recv("session/set_model")[0].message.params).toEqual({
      sessionId: "s1",
      modelId: "claude-sonnet-4-6",
    });
    const result = await Promise.race([
      run(p.setModel("s1", "m2")).then(
        () => "resolved",
        (err: Error) => err.message,
      ),
      sleep(300).then(() => "hung"),
    ]);
    expect(result).toMatch(/session\/set_model timed out after 50ms/);
  });

  it("times out session/set_config_option after controlTimeoutMs", async () => {
    const t = setup(
      [
        INIT,
        { expect: "session/new", reply: { sessionId: "s1", modes: { currentModeId: "auto" } } },
        { expect: "session/set_config_option" },
      ],
      { controlTimeoutMs: 50 },
    );
    const p = await t.start();
    const result = await Promise.race([
      run(p.newSession({ cwd: "/w" })).then(
        () => "resolved",
        (err: Error) => err.message,
      ),
      sleep(300).then(() => "hung"),
    ]);
    expect(result).toMatch(/session\/set_config_option timed out after 50ms/);
  });

  it("does not apply controlTimeoutMs to session/prompt", async () => {
    const t = setup(
      [INIT, { expect: "session/prompt", delayMs: 150, reply: { stopReason: "end_turn" } }],
      { controlTimeoutMs: 50 },
    );
    const p = await t.start();
    const res = await run(p.prompt("s1", [{ type: "text", text: "hi" }]));
    expect(res).toEqual({ stopReason: "end_turn", usage: undefined });
  });

  it("resolves closeSession cleanly after closeTimeoutMs when agent never replies", async () => {
    const t = setup([INIT, { expect: "session/close" }], { closeTimeoutMs: 50 });
    const p = await t.start();
    const result = await Promise.race([run(p.closeSession("s1")).then(() => "closed"), sleep(300).then(() => "hung")]);
    expect(result).toBe("closed");
    expect(t.recv("session/close")).toHaveLength(1);
  });

  const permStep = [
    INIT,
    { expect: "session/prompt", toolCall: { name: "run_command", toolCallId: "t1" }, reply: { stopReason: "end_turn" } },
  ];
  const permReply = (t: ReturnType<typeof setup>) =>
    t.entries().find((e) => e.kind === "recv" && e.message.id === "agent-1" && e.message.method === undefined).message
      .result;

  it("returns the permission handler's choice to agy", async () => {
    const t = setup(permStep);
    const p = await t.start();
    let seen: AcpPermissionRequest | undefined;
    p.onPermissionRequest(async (r) => {
      seen = r;
      return { outcome: { outcome: "selected", optionId: "allow" } };
    });
    await run(p.prompt("s1", []));
    expect(seen).toMatchObject({ sessionId: "s1", toolCall: { toolCallId: "t1" } });
    expect(permReply(t)).toEqual({ outcome: { outcome: "selected", optionId: "allow" } });
  });

  it("permission without handler rejects once", async () => {
    const t = setup(permStep);
    const p = await t.start();
    await run(p.prompt("s1", []));
    expect(permReply(t)).toEqual({ outcome: { outcome: "selected", optionId: "deny" } });
  });

  it("permission without reject option cancels", async () => {
    const agent = `
      import readline from "node:readline";
      const send = (msg) => console.log(JSON.stringify({jsonrpc: "2.0", ...msg}));
      let prompt;
      readline.createInterface({ input: process.stdin }).on("line", line => {
        const {method, id, result} = JSON.parse(line);
        if (method === "initialize") send({ id, result: {} });
        if (method === "session/prompt") {
          prompt = id;
          send({id: "perm", method: "session/request_permission",
            params: {sessionId: "s", toolCall: { toolCallId: "x" }, options: []}});
        }
        if (id === "perm") send({ id: prompt, result: { stopReason: result.outcome.outcome } });
      });`;
    const p = await setup([], { args: ["--input-type=module", "-e", agent] }).start();
    await expect(run(p.prompt("s", []))).resolves.toMatchObject({ stopReason: "cancelled" });
  });

  it("dispose is idempotent and resolves after exit", async () => {
    const t = setup([INIT]);
    const p = await t.start();
    await Promise.all([p.dispose(), p.dispose()]);
    await p.dispose();
    await expect(p.exited).resolves.toBeDefined();
  });

  it("rejects a pending prompt when disposed, even with a write still in flight", async () => {
    const p = await setup([INIT, { expect: "session/prompt" }]).start();
    const prompt = run(p.prompt("s", [{ type: "text", text: "x".repeat(1_000_000) }]));
    await Promise.all([expect(prompt).rejects.toThrow(/connection closed/), p.dispose()]);
    expect(p.connectionClosed).toBe(true);
    await expect(p.exited).resolves.toBeDefined();
  });

  it("dispose SIGKILLs a child that ignores SIGTERM", async () => {
    const dir = mkdtempSync(path.join(os.tmpdir(), "agy-stubborn-"));
    const script = path.join(dir, "stubborn.mjs");
    writeFileSync(
      script,
      `process.on("SIGTERM", () => {});
import readline from "node:readline";
const rl = readline.createInterface({ input: process.stdin });
rl.on("line", (l) => { const m = JSON.parse(l); process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: m.id, result: {} }) + "\\n"); });
setInterval(() => {}, 1000);`,
    );
    const p = await run(AgyAcpProcess.start({
      binaryPath: process.execPath,
      args: [script],
      cwd: dir,
      env: process.env,
    }));
    procs.push(p);
    await p.dispose();
    const exit = await p.exited;
    expect(exit.signal).toBe("SIGKILL");
  }, 10_000);
});

describe("AgyProcessPool", () => {
  function entry(name: string) {
    const e = { name, disposed: 0, dispose: async () => void e.disposed++ };
    return e;
  }

  it("reuses entries for same key and fingerprint", async () => {
    const pool = new AgyProcessPool<ReturnType<typeof entry>>();
    let calls = 0;
    const create = async () => (calls++, entry("a"));
    const [a, b] = await Promise.all([pool.acquire("k", "f", create), pool.acquire("k", "f", create)]);
    expect(a).toBe(b);
    expect(calls).toBe(1);
    expect(pool.get("k")).toBe(a);
    expect(await pool.acquire("k", "f", create)).toBe(a);
    expect(calls).toBe(1);
  });

  it("replaces on fingerprint change", async () => {
    const pool = new AgyProcessPool<ReturnType<typeof entry>>();
    const a = await pool.acquire("k", "f1", async () => entry("a"));
    const b = await pool.acquire("k", "f2", async () => entry("b"));
    expect(a.disposed).toBe(1);
    expect(b).not.toBe(a);
    expect(pool.get("k")).toBe(b);
  });

  it("adopts the fingerprint of the actual entry when a legacy session fell back to fresh", async () => {
    const pool = new AgyProcessPool<PoolEntry>();
    const fresh = { ...entry("fresh"), fingerprint: "fresh" };
    const created = await pool.acquire("k", "legacy", async () => fresh);
    const again = await pool.acquire("k", "fresh", async () => entry("unexpected"));
    expect(again).toBe(created);
    const legacy = await pool.acquire("k", "legacy", async () => entry("legacy"));
    expect(legacy).not.toBe(created);
  });

  it("separates keys and disposes all", async () => {
    const pool = new AgyProcessPool<ReturnType<typeof entry>>();
    const a = await pool.acquire("k1", "f", async () => entry("a"));
    const b = await pool.acquire("k2", "f", async () => entry("b"));
    expect(a).not.toBe(b);
    await pool.disposeAll();
    expect([a.disposed, b.disposed]).toEqual([1, 1]);
    expect(pool.get("k1")).toBeUndefined();
  });

  it("clears the key when create rejects and allows retry", async () => {
    const pool = new AgyProcessPool<PoolEntry>();
    await expect(pool.acquire("k", "f", async () => Promise.reject(new Error("nope")))).rejects.toThrow("nope");
    expect(pool.get("k")).toBeUndefined();
    const e = { dispose: async () => {} };
    expect(await pool.acquire("k", "f", async () => e)).toBe(e);
  });

  it("release disposes one entry and tolerates missing or failed ones", async () => {
    const pool = new AgyProcessPool<ReturnType<typeof entry>>();
    const a = await pool.acquire("k", "f", async () => entry("a"));
    await pool.release("k");
    await pool.release("missing");
    expect(a.disposed).toBe(1);
    const failing = pool.acquire("x", "f", async () => Promise.reject(new Error("e")));
    await pool.release("x");
    await expect(failing).rejects.toThrow("e");
  });

  it("acquires a new fingerprint even if the pending creation fails", async () => {
    const pool = new AgyProcessPool<ReturnType<typeof entry>>();
    const bad = pool.acquire("y", "f1", async () => Promise.reject(new Error("e")));
    const next = pool.acquire("y", "f2", async () => entry("n"));
    await expect(bad).rejects.toThrow("e");
    expect((await next).name).toBe("n");
  });
});

describe("AgyProcessPoolRegistry", () => {
  function entry(name: string) {
    const e = { name, disposed: 0, dispose: async () => void e.disposed++ };
    return e;
  }

  afterEach(() => {
    vi.useRealTimers();
  });

  it("lets a new owner reuse warm sessions during handover", async () => {
    vi.useFakeTimers();
    const registry = new AgyProcessPoolRegistry<ReturnType<typeof entry>>(1_000);
    const h1 = registry.attach();
    const warm = await h1.pool.acquire("s1", "fp", async () => entry("warm"));

    await h1.detach();
    await vi.advanceTimersByTimeAsync(500);
    expect(warm.disposed).toBe(0);
    expect(h1.pool.get("s1")).toBe(warm);

    const h2 = registry.attach();
    expect(h2.pool).toBe(h1.pool);
    await vi.advanceTimersByTimeAsync(2_000);
    expect(warm.disposed).toBe(0);
    expect(h2.pool.get("s1")).toBe(warm);

    await h2.detach("shutdown");
    expect(warm.disposed).toBe(1);
  });

  it("disposes pool after handoverMs when no new owner attaches", async () => {
    vi.useFakeTimers();
    const registry = new AgyProcessPoolRegistry<ReturnType<typeof entry>>();
    const h1 = registry.attach();
    const warm = await h1.pool.acquire("s1", "fp", async () => entry("warm"));

    await h1.detach();
    await vi.advanceTimersByTimeAsync(HANDOVER_TIMEOUT_MS - 1);
    expect(warm.disposed).toBe(0);

    await vi.advanceTimersByTimeAsync(1);
    expect(warm.disposed).toBe(1);
    expect(h1.pool.get("s1")).toBeUndefined();
  });

  it("disposes immediately when the last owner shuts down", async () => {
    const registry = new AgyProcessPoolRegistry<ReturnType<typeof entry>>(60_000);
    const h1 = registry.attach();
    const warm = await h1.pool.acquire("s1", "fp", async () => entry("warm"));

    await h1.detach("shutdown");
    expect(warm.disposed).toBe(1);
    expect(h1.pool.get("s1")).toBeUndefined();
  });

  it("counts each owner once and lets the last owner cancel its handover on shutdown", async () => {
    vi.useFakeTimers();
    const registry = new AgyProcessPoolRegistry<ReturnType<typeof entry>>(1_000);
    const h1 = registry.attach();
    const h2 = registry.attach();
    const warm = await h1.pool.acquire("s1", "fp", async () => entry("warm"));

    await h1.detach();
    await h1.detach();
    await vi.advanceTimersByTimeAsync(2_000);
    expect(warm.disposed).toBe(0);

    await h2.detach();
    expect(warm.disposed).toBe(0);
    await Promise.all([h2.detach("shutdown"), h2.detach("shutdown")]);
    expect(warm.disposed).toBe(1);
  });

  it("keeps the pool alive while another owner is attached", async () => {
    vi.useFakeTimers();
    const registry = new AgyProcessPoolRegistry<ReturnType<typeof entry>>(1_000);
    const h1 = registry.attach();
    const h2 = registry.attach();
    const warm = await h1.pool.acquire("s1", "fp", async () => entry("warm"));

    await h1.detach("shutdown");
    expect(warm.disposed).toBe(0);
    await vi.advanceTimersByTimeAsync(2_000);
    expect(warm.disposed).toBe(0);

    await h2.detach("shutdown");
    expect(warm.disposed).toBe(1);
  });

  it("ignores shutdown from an owner replaced during handover", async () => {
    vi.useFakeTimers();
    const registry = new AgyProcessPoolRegistry<ReturnType<typeof entry>>(1_000);
    const h1 = registry.attach();
    const warm = await h1.pool.acquire("s1", "fp", async () => entry("warm"));
    await h1.detach();

    const h2 = registry.attach();
    await h2.detach();

    await h1.detach("shutdown");
    expect(warm.disposed).toBe(0);

    await vi.advanceTimersByTimeAsync(1_000);
    expect(warm.disposed).toBe(1);
  });

  it.each(["handover", "shutdown"] as const)(
    "an owner detached for %s cannot cancel another owner's handover",
    async (reason) => {
      vi.useFakeTimers();
      const registry = new AgyProcessPoolRegistry<ReturnType<typeof entry>>(1_000);
      const first = registry.attach();
      const last = registry.attach();
      const warm = await first.pool.acquire("s1", "fp", async () => entry("warm"));

      await first.detach(reason);
      await last.detach();
      await first.detach("shutdown");
      expect(warm.disposed).toBe(0);
      await vi.advanceTimersByTimeAsync(1_000);
      expect(warm.disposed).toBe(1);
    },
  );

  it("disposes new sessions even while a previous shutdown is pending", async () => {
    const registry = new AgyProcessPoolRegistry<PoolEntry>(1_000);
    let resolveS1!: () => void;
    let s1Disposed = 0;
    const s1: PoolEntry = {
      dispose: () =>
        new Promise<void>((resolve) => {
          s1Disposed++;
          resolveS1 = resolve;
        }),
    };
    let s2Disposed = 0;
    const s2: PoolEntry = {
      dispose: async () => {
        s2Disposed++;
      },
    };

    const h1 = registry.attach();
    await h1.pool.acquire("s1", "fp", async () => s1);
    const d1 = h1.detach("shutdown");
    await vi.waitFor(() => expect(s1Disposed).toBe(1));

    const h2 = registry.attach();
    await h2.pool.acquire("s2", "fp", async () => s2);
    const d2 = h2.detach("shutdown");
    await vi.waitFor(() => expect(s2Disposed).toBe(1));
    expect(h2.pool.get("s2")).toBeUndefined();

    resolveS1();
    await Promise.all([d1, d2]);
    expect(s1Disposed).toBe(1);
    expect(s2Disposed).toBe(1);
  });

  it("swallows pool.disposeAll rejection when handover timer fires", async () => {
    vi.useFakeTimers();
    const unhandled: unknown[] = [];
    const onUnhandled = (reason: unknown) => unhandled.push(reason);
    process.on("unhandledRejection", onUnhandled);
    try {
      const registry = new AgyProcessPoolRegistry<ReturnType<typeof entry>>(50);
      const h1 = registry.attach();
      vi.spyOn(h1.pool, "disposeAll").mockRejectedValueOnce(new Error("timer dispose boom"));

      await h1.detach();
      await vi.advanceTimersByTimeAsync(50);
      expect(unhandled).toEqual([]);
    } finally {
      process.off("unhandledRejection", onUnhandled);
    }
  });
});
