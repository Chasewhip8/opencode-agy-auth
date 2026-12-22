import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { Effect } from "effect";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { AgyProbe } from "../../packages/opencode/acp/binary";
import { type ProcessPool, ProcessPoolRegistry } from "../../packages/opencode/acp/pool";
import * as installer from "../../packages/opencode/bridge/install";
import {
  FORK_HEADER,
  KIND_HEADER,
  AGY_ACP_PROVIDER_ID as providerID,
  SESSION_HEADER,
} from "../../packages/opencode/constants";
import plugin from "../../packages/opencode/index";
import type { RegistrationOptions } from "../../packages/opencode/provider/register";
import type { LiveSession } from "../../packages/opencode/session/live";
import { LiveTurn } from "../../packages/opencode/session/turn";
import { host } from "../fixtures/host";

const neon = "gemini-4-neon";
const high = `${neon}-high`;
const low = `${neon}-low`;
const inventory = (...ids: string[]) => ({ recognized: true, models: ids.map((modelId) => ({ modelId })) });
const probe = () => Effect.succeed<AgyProbe>({ status: "ready", version: "1.6.2", path: "/fake/agy" });
const defaults = { env: {}, probe, listModels: () => Effect.succeed(inventory(low, high, "standalone")) };
const login = (id: string) => ({ id, value: { type: "external" as const, methodID: "oauth-personal" } });
const hosts: ReturnType<typeof host>[] = [];
function setup(directory?: string) {
  const h = host(directory);
  hosts.push(h);
  return h;
}
async function start(options: RegistrationOptions = {}) {
  const h = setup();
  const deps = await h.start({ ...defaults, ...options });
  return { ...h, deps };
}
afterEach(async () => {
  await Promise.all(hosts.splice(0).map((h) => h.close()));
  vi.restoreAllMocks();
});

describe("native OpenCode registration", () => {
  it("keeps the storage namespace, ignores remote workspaces and releases scoped hooks", async () => {
    const remote = setup();
    remote.location.workspaceID = "remote";
    expect(plugin.id).toBe("google-agy");
    await remote.run(plugin.effect(remote.ctx));
    expect(remote.hooks.size).toBe(0);
    const h = await start();
    expect(h.hooks.size).toBeGreaterThan(0);
    await h.close();
    expect(h.hooks.size).toBe(0);
    expect(h.catalog().models.size).toBe(0);
  });

  it("routes exact ACP IDs with and without the picker overlay and rejects unrelated overrides", async () => {
    const h = await start();
    const model = h.catalog().models.get(neon);
    expect(model).toMatchObject({
      settings: { agyModelId: high },
      variants: [
        { id: "low", settings: { agyModelId: low } },
        { id: "high", settings: { agyModelId: high } },
      ],
    });
    expect((await h.model(neon)).modelId).toBe(high);
    expect((await h.model(neon, low)).modelId).toBe(low);
    expect((await h.model("standalone")).modelId).toBe("standalone");
    expect((await h.model("standalone", "standalone")).modelId).toBe("standalone");
    await expect(h.model(neon, "standalone")).rejects.toThrow(/not available/);
    await expect(h.model("standalone", low)).rejects.toThrow(/not available/);
    expect(await h.call("sdk", {}, "other")).toEqual({});
  });

  it("rechecks a cached SDK selection against the new account before sending it to agy", async () => {
    const h = await start({
      listModels: () => Effect.succeed(inventory(high, low)),
    });
    const event = await h.call("sdk", {
      model: { providerID, settings: { agyModelId: high } },
      options: {},
      sdk: undefined as { languageModel(id: string): { modelId: string } } | undefined,
    });
    const cached = event.sdk!;
    expect(cached.languageModel(neon).modelId).toBe(high);
    h.connect(login("new"));
    const active = await Effect.runPromise(h.deps.auth());
    h.deps.onModels!(inventory(low).models, active);
    await vi.waitFor(() => expect(h.catalog().models.get(neon)?.variants).toHaveLength(1));
    expect(() => cached.languageModel(neon)).toThrow(/not available/);
    expect((await h.model(neon)).modelId).toBe(low);
  });

  it("uses current fork and cwd information only for primary requests, without host retries", async () => {
    const h = await start();
    const sessionID = "ses_child";
    h.sessions.set(sessionID, { fork: { sessionID: "ses_parent" }, location: { directory: "/first" } });
    const request = (kind: string) => h.call("model.request", { sessionID, kind, headers: {} });
    expect((await request("primary")).headers).toEqual({
      [SESSION_HEADER]: sessionID,
      [KIND_HEADER]: "primary",
      [FORK_HEADER]: "ses_parent",
    });
    expect((await request("title")).headers).not.toHaveProperty(FORK_HEADER);
    expect(await Effect.runPromise(h.deps.resolveCwd!(sessionID))).toBe("/first");
    h.sessions.set(sessionID, { location: { directory: "/second" } });
    expect(await Effect.runPromise(h.deps.resolveCwd!(sessionID))).toBe("/second");
    expect((await request("primary")).headers).not.toHaveProperty(FORK_HEADER);
    expect(await Effect.runPromise(h.deps.resolveCwd!("ses_absent"))).toBeUndefined();
    expect(await Effect.runPromise(h.deps.resolveCwd!("invalid"))).toBeUndefined();
    const retry = { decision: { retry: true, delay: 100 } };
    expect((await h.call("retry", retry, "other")).decision.retry).toBe(true);
    expect((await h.call("retry", retry)).decision).toEqual({ retry: false });
  });

  it("preserves the system prefix and marks tool errors without mutating sibling metadata", async () => {
    const h = await start();
    const system = [{ text: "current date", metadata: { experimental: { instructions: [{ key: "core/date" }] } } }];
    const aborted = { type: "tool-result", result: { type: "error", value: { error: { type: "aborted" } } } };
    const native = Object.freeze({ other: { key: 1 }, [providerID]: { id: 42 } });
    const output = { type: "tool-result", result: { type: "text", value: "ok" } };
    const messages = [
      { role: "tool", content: [{ ...aborted, native }, output] },
      {
        role: "assistant",
        content: [
          { type: "text", text: "hello" },
          { type: "tool-result", result: { type: "error" } },
        ],
      },
      { role: "user", content: [aborted] },
      { role: "tool", content: [output] },
      { role: "assistant", content: [] },
    ];
    const out = await h.call("context", { system, messages });
    expect(out.system).toBe(system);
    expect(out.messages[0]!.content[0]).toMatchObject({
      native: { other: { key: 1 }, [providerID]: { id: 42, toolError: true, toolAborted: true } },
    });
    expect(native[providerID]).toEqual({ id: 42 });
    expect(out.messages[0]!.content[1]).toBe(output);
    expect(out.messages[1]!.content[1]).toMatchObject({
      providerMetadata: { [providerID]: { toolError: true, toolAborted: false } },
    });
    for (const i of [2, 3, 4]) expect(out.messages[i]).toBe(messages[i]);
  });
});

describe("account-scoped discovery", () => {
  it("serves a warm catalog while probing and never applies a stale probe to another account", async () => {
    const delayed = Promise.withResolvers<AgyProbe>();
    const h = setup();
    h.connect(login("A"));
    h.map.set("catalog/credential:A", [{ modelId: "a" }]);
    const check = vi
      .fn()
      .mockReturnValueOnce(Effect.promise(() => delayed.promise))
      .mockReturnValue(probe());
    const list = vi.fn(() => Effect.succeed(inventory("b")));
    const deps = await h.start({ ...defaults, probe: check, listModels: list });
    expect([...h.catalog().models.keys()]).toEqual(["a"]);
    h.connect(login("B"));
    const next = await Effect.runPromise(deps.auth());
    await vi.waitFor(() => expect([...h.catalog().models.keys()]).toEqual(["b"]));
    delayed.resolve({ status: "missing" });
    deps.onContextLimit!("b", 32768, next);
    await vi.waitFor(() => expect(h.catalog().models.get("b")).toMatchObject({ limit: { context: 32768 } }));
    expect(list).toHaveBeenCalledOnce();
  });

  it("ignores late discovery, session/new, limit and auth callbacks from an obsolete account", async () => {
    const delayed = Promise.withResolvers<ReturnType<typeof inventory>>();
    const h = setup();
    h.connect(login("A"));
    h.map.set("catalog/credential:A", [{ modelId: "cached-a" }]);
    const list = vi
      .fn()
      .mockReturnValueOnce(Effect.promise(() => delayed.promise))
      .mockReturnValue(Effect.succeed(inventory("only-b")));
    const deps = await h.start({ ...defaults, listModels: list });
    const a = await Effect.runPromise(deps.auth());
    expect([...h.catalog().models.keys()]).toEqual(["cached-a"]);
    h.connect(login("B"));
    h.event("credential.switched", { integrationID: providerID });
    await vi.waitFor(() => expect(h.catalog().models.has("only-b")).toBe(true));
    const b = await Effect.runPromise(deps.auth());
    delayed.resolve(inventory("late-a"));
    deps.onModels!([{ modelId: "turn-a" }], a);
    deps.onContextLimit!("only-b", 77, a);
    deps.onAuthStatus!("old error", a);
    deps.onAuthStatus!("sign in", b);
    deps.onAuthStatus!(undefined, b);
    await vi.waitFor(() => expect(h.statuses).toHaveLength(2));
    expect(h.statuses).toMatchObject([
      { connection: { id: "B" }, status: { status: "needs_auth", message: "sign in" } },
      { connection: { id: "B" }, status: undefined },
    ]);
    expect(h.catalog().connection).toMatchObject({ id: "B" });
    expect([...h.catalog().models.keys()]).toEqual(["only-b"]);
    expect(h.map.get("catalog/credential:A")).toEqual([{ modelId: "cached-a" }]);
    expect(h.map.get("catalog/credential:B")).toEqual([{ modelId: "only-b" }]);
    expect(list).toHaveBeenCalledTimes(2);
  });

  it("bounds startup and lets a session's inventory supersede an older CLI result", async () => {
    const delayed = Promise.withResolvers<ReturnType<typeof inventory>>();
    const h = await start({ startupMs: 5, listModels: () => Effect.promise(() => delayed.promise) });
    const auth = await Effect.runPromise(h.deps.auth());
    expect(h.catalog().models.size).toBe(0);
    h.deps.onModels!(inventory(high, low).models, auth);
    await vi.waitFor(() => expect(h.catalog().models.has(neon)).toBe(true));
    delayed.resolve(inventory("stale"));
    h.deps.onModels!([], auth);
    h.deps.onModels!(inventory(low, high).models, auth);
    h.deps.onContextLimit!(low, -1, auth);
    h.deps.onContextLimit!(low, 42000, auth);
    await vi.waitFor(() => expect(h.catalog().models.get(neon)).toMatchObject({ limit: { context: 42000 } }));
    expect(h.reloads).toEqual(["provider", "model", "provider", "model"]);
    expect(h.map.get("catalog/none")).toEqual([{ modelId: high }, { modelId: low, contextLimit: 42000 }]);
  });

  it("interrupts pending discovery and discards post-disposal callbacks", async () => {
    const started = Promise.withResolvers<void>();
    const stopped = vi.fn();
    const h = await start({
      startupMs: 0,
      listModels: () =>
        Effect.callback<never>(() => {
          started.resolve();
          return Effect.sync(stopped);
        }),
    });
    await started.promise;
    const auth = await Effect.runPromise(h.deps.auth());
    await h.close();
    expect(stopped).toHaveBeenCalledOnce();
    h.deps.onModels!(inventory("late").models, auth);
    expect(h.map.has("catalog/none")).toBe(false);
    expect(h.reloads).toEqual([]);
  });

  it("retains only this account's cache on lookup failure, clearing it on a recognized empty inventory", async () => {
    const h = setup();
    h.map.set("catalog/none", [{ modelId: "present" }]);
    const list = vi
      .fn()
      .mockReturnValueOnce(Effect.fail(new Error("offline")))
      .mockReturnValueOnce(Effect.succeed({ models: [], recognized: false }))
      .mockReturnValueOnce(Effect.succeed(inventory()));
    await h.start({ ...defaults, listModels: list });
    expect(h.catalog().models.has("present")).toBe(true);
    h.event("credential.updated", { integrationID: "other" });
    h.event("credential.updated", { integrationID: providerID });
    await vi.waitFor(() => expect(list).toHaveBeenCalledTimes(2));
    expect(h.catalog().models.has("present")).toBe(true);
    h.event("credential.updated", { integrationID: providerID });
    await vi.waitFor(() => expect(h.catalog().models.size).toBe(0));
    expect(h.map.get("catalog/none")).toEqual([]);
  });

  it("re-resolves billing credentials at request time and never falls back when one is broken", async () => {
    const list = vi.fn(() => Effect.succeed(inventory("same")));
    const h = await start({ listModels: list });
    h.connect({ id: "user", value: { type: "key", key: "test-value" } });
    const key = await Effect.runPromise(h.deps.auth());
    expect(key.identity).not.toContain("test-value");
    await vi.waitFor(() => expect(list).toHaveBeenCalledWith("/fake/agy", { GEMINI_API_KEY: "test-value" }));
    h.connect({ id: "user", value: { type: "external", methodID: "agent-platform" } });
    expect((await Effect.runPromise(h.deps.auth())).method).toBe("agent-platform");
    await vi.waitFor(() => expect(list).toHaveBeenCalledWith("/fake/agy", { AGY_ADC_AUTH: "true" }));
    h.connect({ id: "user", value: { type: "key", key: "" } });
    await expect(Effect.runPromise(h.deps.auth())).rejects.toThrow(/Reconnect/);
    expect(h.catalog().models.size).toBe(0);
    expect(JSON.stringify([...h.map])).not.toContain("test-value");
  });

  it.each<AgyProbe>([
    { status: "missing" },
    { status: "too_old", path: "agy", version: "1.0.1" },
    { status: "failed", path: "agy", error: "unrecognized version" },
  ])("suppresses stale models and refuses to install with $status CLI", async (result) => {
    const h = setup();
    h.map.set("catalog/none", [{ modelId: "stale" }]);
    const deps = await h.start({ ...defaults, probe: () => Effect.succeed(result) });
    await expect(Effect.runPromise(deps.ensurePlugin())).rejects.toMatchObject({
      code: result.status === "failed" ? "other" : result.status,
    });
    await vi.waitFor(() => expect(h.catalog().models.size).toBe(0));
    expect(h.map.get("catalog/none")).toEqual([{ modelId: "stale" }]);
  });
});

const sessionID = "ses_task";
const record = {
  agySessionId: "conversation",
  messageHashes: ["saved"],
  fingerprint: "fp",
  updatedAt: Date.now(),
  pendingTurn: true,
  deliveredCount: 1,
  submittedHashes: ["unanswered"],
  interrupted: false,
};
async function seedSession(pool: ProcessPool<LiveSession>) {
  const live = {
    busy: false,
    turn: undefined as LiveTurn | undefined,
    record: { ...record },
    cancelTurn: vi.fn(),
    dispose: vi.fn(async () => {}),
  };
  await Effect.runPromise(pool.acquire(sessionID, "fp", Effect.succeed(live as unknown as LiveSession)));
  return live;
}
describe("session lifetime", () => {
  it.each(["session.deleted", "session.moved"])("forgets both process and checkpoint on %s", async (type) => {
    const h = await start();
    const live = await seedSession(h.deps.pool);
    await Effect.runPromise(h.deps.store.set(sessionID, record));
    live.dispose.mockRejectedValueOnce(new Error("already closed"));
    h.event(type, { sessionID });
    await vi.waitFor(() => expect(h.map.has(`sessions/${sessionID}`)).toBe(false));
    expect(h.deps.pool.get(sessionID)).toBeUndefined();
  });

  it("retires only idle children, leaving their saved state resumable", async () => {
    const h = await start();
    const live = await seedSession(h.deps.pool);
    await Effect.runPromise(h.deps.store.set(sessionID, record));
    const idle = (background: unknown[] = []) => h.call("experimental.idle", { sessionID, background });
    await idle();
    h.sessions.set(sessionID, { parentID: "ses_parent", location: { directory: "/child" } });
    await idle([{ kind: "shell" }]);
    live.busy = true;
    await idle();
    live.busy = false;
    live.turn = new LiveTurn();
    await idle();
    expect(live.dispose).not.toHaveBeenCalled();
    live.turn = undefined;
    await idle();
    expect(live.dispose).toHaveBeenCalledOnce();
    expect(await Effect.runPromise(h.deps.store.get(sessionID))).toEqual(record);
  });

  it("shares warm processes across reloads but respects location ownership on shutdown", async () => {
    const poolRegistry = new ProcessPoolRegistry<LiveSession>();
    const a = await start({ poolRegistry });
    const live = await seedSession(a.deps.pool);
    await a.close();
    const b = await start({ poolRegistry });
    expect(b.deps.pool.get(sessionID)).toBe(live);
    b.event("location.shutdown", {}, { directory: "/another" });
    // Process one event after the unrelated shutdown before checking ownership.
    b.event("credential.updated", { integrationID: providerID });
    await vi.waitFor(() => expect(b.reloads.length).toBeGreaterThan(2));
    expect(live.dispose).not.toHaveBeenCalled();
    b.event("location.shutdown", {}, b.location);
    await vi.waitFor(() => expect(live.dispose).toHaveBeenCalledOnce());
  });

  it.each([true, false])(
    "cancels an abandoned tool turn and releases only a stuck process (stuck=%s)",
    async (stuck) => {
      const h = await start();
      h.deps.cancelSettleTimeoutMs = 5;
      const live = await seedSession(h.deps.pool);
      live.turn = new LiveTurn();
      if (stuck) live.turn.done = Effect.never;
      const detach = (live.turn.detachAbort = vi.fn());
      h.event("session.execution.failed", { sessionID });
      await vi.waitFor(() => expect(h.map.get(`sessions/${sessionID}`)).toMatchObject({ interrupted: true }));
      const saved = await Effect.runPromise(h.deps.store.get(sessionID));
      expect(saved).not.toHaveProperty("submittedHashes");
      expect(saved).not.toHaveProperty("pendingTurn");
      expect(saved).not.toHaveProperty("deliveredCount");
      expect(live.cancelTurn).toHaveBeenCalledOnce();
      expect(detach).toHaveBeenCalledOnce();
      expect(live.dispose).toHaveBeenCalledTimes(stuck ? 1 : 0);
    },
  );

  it("cancels a parked MCP call through the actual ACP transport on interruption", async (test) => {
    const dir = mkdtempSync(join(tmpdir(), "agy-host-"));
    const h = setup(dir);
    const log = join(dir, "agent.log");
    const path = join(dir, "agy");
    const scenario = join(dir, "scenario.json");
    writeFileSync(
      path,
      `#!/bin/sh\nexec "${process.execPath}" "${resolve("test/fixtures/fake-acp-agent.mjs")}" "$@"\n`,
      { mode: 0o700 },
    );
    writeFileSync(
      scenario,
      JSON.stringify([
        { expect: "initialize", reply: { protocolVersion: 1 } },
        { expect: "authenticate", reply: {} },
        {
          expect: "session/new",
          reply: { sessionId: "a", models: { availableModels: [{ modelId: high }], currentModelId: high } },
        },
        {
          expect: "session/prompt",
          callMcp: { tool: "read", args: {}, toolCallId: "t1" },
          reply: { stopReason: "cancelled" },
        },
      ]),
    );
    test.onTestFinished(async () => {
      await h.poolRegistry.pool.disposeAll();
      rmSync(dir, { recursive: true, force: true });
    });
    const install = vi.fn();
    vi.spyOn(installer, "createAgyPluginInstaller").mockReturnValue(Effect.succeed(Effect.sync(install)));
    const deps = await h.start({
      ...defaults,
      probe: () => Effect.succeed({ status: "ready" as const, version: "1.6.2", path }),
      env: { FAKE_ACP_SCENARIO: scenario, FAKE_ACP_LOG: log },
    });
    const model = await h.model(neon, high);
    expect(install).not.toHaveBeenCalled();
    const result = await model.doGenerate({
      headers: { [SESSION_HEADER]: sessionID },
      prompt: [{ role: "user", content: [{ type: "text", text: "read" }] }],
      tools: [{ type: "function", name: "read", inputSchema: { type: "object" } }],
    });
    expect(install).toHaveBeenCalledOnce();
    expect(result.finishReason.unified).toBe("tool-calls");
    const live = deps.pool.get(sessionID)!;
    expect(live.turn).toBeDefined();
    h.event("session.execution.interrupted", { sessionID });
    await vi.waitFor(() => expect(live.turn).toBeUndefined());
    expect(readFileSync(log, "utf8")).toContain("session/cancel");
    expect(await Effect.runPromise(deps.store.get(sessionID))).toMatchObject({ interrupted: true });
  });
});
