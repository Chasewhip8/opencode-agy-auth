import { readFileSync } from "node:fs";
import { join } from "node:path";
import { Effect } from "effect";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { tempDir } from "../fixtures/temp-dir";
import {
  AUTH,
  assistantCall,
  bridgeTexts,
  chunk,
  END,
  errorsOf,
  finishOf,
  harness,
  INIT,
  NEW,
  opts,
  PROMPT_OK,
  promptTexts,
  READ_TOOL,
  readCall,
  run,
  sharedSessions,
  textOf,
  toolResult,
  user,
} from "./harness";

const stalled = [INIT, { expect: "authenticate" }];
const success = [INIT, AUTH, NEW, PROMPT_OK];

function scenario(runs: unknown[][], shared?: ReturnType<typeof sharedSessions>) {
  const file = join(tempDir("agy-startup-"), "debug.log");
  const h = harness({ runs }, { ...shared, env: { AGY_ACP_DEBUG: "1", AGY_ACP_DEBUG_FILE: file } });
  const exits = () => readFileSync(file, "utf8").match(/ exit code=/g)?.length ?? 0;
  const authenticating = (attempt: number) =>
    vi.waitFor(() => expect(h.recv("authenticate")).toHaveLength(attempt), { timeout: 3_000 });
  const timeout = async () => {
    await authenticating(1);
    await vi.advanceTimersByTimeAsync(60_000);
    await vi.waitFor(() => expect(h.deps.log).toHaveBeenCalledWith("warn", expect.stringMatching(/authenticate/)));
    expect(exits()).toBe(1);
    expect(h.starts()).toHaveLength(1);
  };
  const retry = async () => {
    await timeout();
    await vi.advanceTimersByTimeAsync(5_000);
    await authenticating(2);
  };
  return { h, exits, authenticating, timeout, retry };
}

describe("primary ACP startup", () => {
  beforeEach(() => {
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
  });
  afterEach(() => {
    vi.useRealTimers();
  });

  it("replaces a stalled OAuth process without delaying a concurrent session or repeating work", async () => {
    const shared = sharedSessions();
    const read = { expect: "session/prompt", callMcp: readCall("t1", "a"), notifyAfter: [chunk("done")], reply: END };
    const { h, retry, authenticating } = scenario([stalled, [INIT, AUTH, NEW, read]], shared);
    const peer = harness([INIT, AUTH, NEW, read], shared);
    const ask = (key: string) => opts([user("read")], { tools: [READ_TOOL] }, key);
    const reply = (key: string) =>
      opts([user("read"), assistantCall("t1", { path: "a" }), toolResult("t1", key)], { tools: [READ_TOOL] }, key);
    const result = run(h, ask("slow"));
    await authenticating(1);
    // The peer starts while the first handshake is stuck and stays parked across recovery.
    expect(finishOf(await run(peer, ask("peer"))).finishReason.unified).toBe("tool-calls");
    await retry();
    expect(finishOf(await result).finishReason.unified).toBe("tool-calls");
    for (const [key, worker] of [
      ["slow", h],
      ["peer", peer],
    ] as const) {
      expect(textOf(await run(worker, reply(key)))).toBe("done");
      expect(bridgeTexts(worker)).toEqual([key]);
      expect(worker.recv("session/new")).toHaveLength(1);
      expect(promptTexts(worker)).toEqual([["read"]]);
      expect(worker.replies()).toHaveLength(1);
    }
    expect(peer.starts()).toHaveLength(1);
  });

  it("reports the exhausted handshake phase, reaps both children and permits a later acquisition", async () => {
    const { h, retry, exits } = scenario([stalled, stalled, success]);
    const result = run(h, opts([user("hello")]));
    await retry();
    await vi.advanceTimersByTimeAsync(15_000);
    expect(errorsOf(await result)[0]?.error.message).toMatch(/authenticate.*retry/i);
    expect(exits()).toBe(2);
    expect(h.recv("session/new")).toHaveLength(0);
    expect(h.deps.pool.get("ses-1")).toBeUndefined();
    expect(textOf(await run(h, opts([user("again")])))).toBe("ok");
    expect(promptTexts(h)).toEqual([["again"]]);
  });

  it.each(["initial", "backoff", "retry"])("does not dispatch work after abort during %s", async (phase) => {
    const { h, timeout, retry, authenticating, exits } = scenario([stalled, stalled]);
    const controller = new AbortController();
    const result = run(h, opts([user("hello")], { abortSignal: controller.signal }));
    if (phase === "initial") await authenticating(1);
    else if (phase === "backoff") await timeout();
    else await retry();
    controller.abort(new Error("stopped"));
    expect(errorsOf(await result)[0]?.error.message).toBe("stopped");
    // A shared pool slot owns a pending start, not the interrupted waiter.
    if (phase === "initial") await vi.advanceTimersByTimeAsync(60_000);
    if (phase === "retry") await vi.advanceTimersByTimeAsync(15_000);
    if (phase === "backoff") await vi.advanceTimersByTimeAsync(5_000);
    await h.deps.pool.disposeAll();
    const attempts = phase === "retry" ? 2 : 1;
    expect(h.starts()).toHaveLength(attempts);
    expect(exits()).toBe(attempts);
    expect(h.recv("session/new")).toHaveLength(0);
    expect(h.recv("session/prompt")).toHaveLength(0);
  });

  it("propagates explicit auth failures without retrying even if their text resembles a timeout", async () => {
    const h = harness([INIT, { expect: "authenticate", error: { code: -32000, message: "authenticate timed out" } }]);
    const result = await run(h, opts([user("hello")]));
    expect(errorsOf(result)[0]?.error.message).toMatch(/authentication required/i);
    expect(h.starts()).toHaveLength(1);
  });

  it("does not hide a sign-in error on the fresh process", async () => {
    const denied = { expect: "authenticate", error: { code: -32000, message: "sign-in needed" } };
    const { h, retry, exits } = scenario([stalled, [INIT, denied]]);
    const result = run(h, opts([user("hello")]));
    await retry();
    expect(errorsOf(await result)[0]?.error.message).toMatch(/authentication required/i);
    expect(exits()).toBe(2);
    expect(h.recv("session/new")).toHaveLength(0);
  });

  it.each(["initialize", "api key"])("does not retry a stalled %s handshake", async (phase) => {
    const h = harness(phase === "initialize" ? [{ expect: "initialize" }] : stalled);
    if (phase === "api key") {
      h.deps.auth = () => Effect.succeed({ method: "gemini-api-key", identity: "key", apiKey: "fake" });
    }
    const result = run(h, opts([user("hello")]));
    const method = phase === "initialize" ? "initialize" : "authenticate";
    await vi.waitFor(() => expect(h.recv(method)).toHaveLength(1));
    await vi.advanceTimersByTimeAsync(60_000);
    expect(errorsOf(await result)[0]?.error.message).toContain(method);
    expect(h.starts()).toHaveLength(1);
  });

  it("does not start a second process if the active connection changes while waiting", async () => {
    const { h, timeout } = scenario([stalled]);
    const result = run(h, opts([user("hello")]));
    await timeout();
    h.deps.auth = () => Effect.succeed({ method: "oauth-personal", identity: "another" });
    await vi.advanceTimersByTimeAsync(5_000);
    expect(errorsOf(await result)[0]?.error.message).toMatch(/connection changed/);
    expect(h.starts()).toHaveLength(1);
  });

  it("does not replay a session request whose reply was lost", async () => {
    const h = harness([INIT, AUTH, { expect: "session/new" }]);
    const result = run(h, opts([user("hello")]));
    await vi.waitFor(() => expect(h.recv("session/new")).toHaveLength(1));
    await vi.advanceTimersByTimeAsync(30_000);
    expect(errorsOf(await result)[0]?.error.message).toContain("session/new");
    expect(h.starts()).toHaveLength(1);
    expect(h.recv("session/new")).toHaveLength(1);
    expect(h.recv("session/prompt")).toHaveLength(0);
  });
});
