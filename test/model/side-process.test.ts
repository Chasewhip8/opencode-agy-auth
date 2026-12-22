import path from "node:path";
import { type LanguageModelV3StreamPart } from "@ai-sdk/provider";
import { Effect } from "effect";
import { describe, expect, it, onTestFinished, vi } from "vitest";
import { AGY_SIDE_SPAWN_ARGS, SIDE_POOL_KEY } from "../../packages/opencode/constants";
import { AgyLanguageModel } from "../../packages/opencode/model/language-model";
import { COMPACTION_SYSTEM_TEXT, SIDE_CALL_SYSTEM_TEXT } from "../../packages/opencode/model/side";
import { type AgyAuth, LiveSession } from "../../packages/opencode/session/live";
import {
  AUTH,
  abortOnText,
  at,
  CLOSE,
  chunk,
  END,
  errorsOf,
  finishOf,
  type Harness,
  harness,
  INIT,
  maybeFinish,
  NEW,
  newSession,
  opts,
  PROMPT_OK,
  paramsOf,
  promptReply,
  readUntilText,
  run,
  runModel,
  sideHeaders,
  system,
  textOf,
  trackUnhandledRejections,
  user,
  waitFor,
} from "./harness";

describe("AgyLanguageModel warm side process", () => {
  it("reuses one warm side process across consecutive side calls with model and kind switches", async () => {
    const h = harness([
      INIT,
      AUTH,
      NEW,
      promptReply("Title"),
      CLOSE,
      newSession("s2"),
      { expect: "session/set_model", reply: {} },
      promptReply("## Objective", "s2"),
      CLOSE,
    ]);
    const first = await run(h, opts([system("Generate a title"), user("hello")], sideHeaders("title")));
    expect(errorsOf(first)).toHaveLength(0);
    expect(textOf(first)).toBe("Title");

    const switched = new AgyLanguageModel("claude-sonnet-4-6", h.deps);
    const second = await runModel(
      switched,
      opts([system("Primary prompt"), user("summarize")], sideHeaders("compaction")),
    );
    expect(errorsOf(second)).toHaveLength(0);
    expect(textOf(second)).toBe("## Objective");
    expect(finishOf(second).finishReason.unified).toBe("stop");
    expect(h.starts()).toHaveLength(1);
    expect(at(h.starts()).argv).toEqual([...AGY_SIDE_SPAWN_ARGS]);
    expect(h.recv("session/new")).toHaveLength(2);
    expect(h.recv("session/close")).toHaveLength(2);
    expect(h.recv("session/set_model")).toHaveLength(1);
    expect(paramsOf(h, "session/set_model")).toEqual({ sessionId: "s2", modelId: "claude-sonnet-4-6" });
    const appends = h.recv("session/new").map((e) => e.message.params._meta.antigravity.systemPrompt.append as string);
    expect(appends[0]).toContain("Generate a title");
    expect(appends[0]).not.toContain(COMPACTION_SYSTEM_TEXT);
    expect(appends[1]).toBe(`${COMPACTION_SYSTEM_TEXT}\n\n${SIDE_CALL_SYSTEM_TEXT}`);
  });

  it("replaces the warm side process when auth changes between side calls", async () => {
    let auth: AgyAuth = {
      method: "oauth-personal",
      identity: "oauth:1",
    };
    const h = harness(
      {
        runs: [
          [INIT, AUTH, NEW, promptReply("First"), CLOSE],
          [INIT, AUTH, newSession("s2"), promptReply("Second", "s2"), CLOSE],
        ],
      },
      { deps: { auth: () => Effect.succeed(auth) } },
    );
    const first = await run(h, opts([user("one")], sideHeaders("title")));
    expect(textOf(first)).toBe("First");
    const firstWarm = h.deps.pool.get(SIDE_POOL_KEY)!;

    auth = { method: "gemini-api-key", apiKey: "k-new", identity: "key:2" };
    const second = await run(h, opts([user("two")], sideHeaders("title")));
    expect(errorsOf(second)).toHaveLength(0);
    expect(textOf(second)).toBe("Second");
    expect(h.starts()).toHaveLength(2);
    expect(firstWarm.dead).toBe(true);
    expect(at(h.starts(), 1).env.GEMINI_API_KEY).toBe("set");
    expect(at(h.starts(), 1).env.AGY_ACP_BRIDGE_URL).toBe("unset");
  });

  it("respawns transparently when the warm side process dies between calls", async () => {
    const h = harness({
      runs: [
        [INIT, AUTH, NEW, promptReply("One"), CLOSE],
        [INIT, AUTH, newSession("s2"), promptReply("Two", "s2"), CLOSE],
      ],
    });
    expect(textOf(await run(h, opts([user("one")], sideHeaders("title"))))).toBe("One");
    const warm = h.deps.pool.get(SIDE_POOL_KEY)!;
    await warm.proc.dispose();
    await warm.proc.exited;
    expect(warm.dead).toBe(true);

    const second = await run(h, opts([user("two")], sideHeaders("title")));
    expect(errorsOf(second)).toHaveLength(0);
    expect(textOf(second)).toBe("Two");
    expect(finishOf(second).finishReason.unified).toBe("stop");
    expect(h.starts()).toHaveLength(2);
  });

  it("respawns a warm side process that dies during session/new", async () => {
    const h = harness({
      runs: [
        [INIT, AUTH, NEW, promptReply("One"), CLOSE, { expect: "session/new", exit: 1 }],
        [INIT, AUTH, newSession("s2"), promptReply("Two", "s2"), CLOSE],
      ],
    });
    expect(textOf(await run(h, opts([user("one")], sideHeaders("title"))))).toBe("One");

    const second = await run(h, opts([user("two")], sideHeaders("title")));
    expect(errorsOf(second)).toHaveLength(0);
    expect(textOf(second)).toBe("Two");
    expect(finishOf(second).finishReason.unified).toBe("stop");
    expect(h.starts()).toHaveLength(2);
  });

  it("reports a session/new RPC error without evicting a healthy side process", async () => {
    const h = harness([
      INIT,
      AUTH,
      NEW,
      promptReply("Ok"),
      CLOSE,
      { expect: "session/new", error: { code: -32603, message: "bad session params" } },
      newSession("s2"),
      promptReply("Still warm", "s2"),
      CLOSE,
    ]);
    expect(textOf(await run(h, opts([user("one")], sideHeaders("title"))))).toBe("Ok");
    const warm = h.deps.pool.get(SIDE_POOL_KEY);
    const failed = await run(h, opts([user("two")], sideHeaders("title")));
    expect(errorsOf(failed).map((e) => e.error.message)).toEqual(["bad session params"]);
    expect(h.starts()).toHaveLength(1);
    expect(h.deps.pool.get(SIDE_POOL_KEY)).toBe(warm);
    expect(warm?.dead).toBe(false);
    const afterRpcErr = await run(h, opts([user("three")], sideHeaders("title")));
    expect(errorsOf(afterRpcErr)).toHaveLength(0);
    expect(textOf(afterRpcErr)).toBe("Still warm");
    expect(h.starts()).toHaveLength(1);
  });

  it("respawns at most once even if the replacement dies during a thinking-only retry", async () => {
    const h = harness({
      runs: [
        [INIT, AUTH, NEW, promptReply("One"), CLOSE, { expect: "session/new", exit: 1 }],
        [
          INIT,
          AUTH,
          newSession("s2"),
          { expect: "session/prompt", notify: [chunk("hmm", "agent_thought_chunk", "s2")], reply: END },
          CLOSE,
          { expect: "session/new", exit: 1 },
        ],
      ],
    });
    expect(textOf(await run(h, opts([user("one")], sideHeaders("title"))))).toBe("One");
    const bounded = await run(h, opts([user("two")], sideHeaders("title")));
    expect(errorsOf(bounded)).toHaveLength(1);
    expect(at(errorsOf(bounded)).error).toMatchObject({ code: "crash" });
    expect(h.starts()).toHaveLength(2);
  });

  it("evicts a side process on session/new timeout and recovers on the next call", async () => {
    const h = harness(
      {
        runs: [
          [INIT, AUTH, NEW, promptReply("One"), CLOSE, { expect: "session/new" }],
          [INIT, AUTH, newSession("s2"), promptReply("Fresh", "s2"), CLOSE],
        ],
      },
      { deps: { controlTimeoutMs: 50 } },
    );
    expect(textOf(await run(h, opts([user("one")], sideHeaders("title"))))).toBe("One");
    const wedged = h.deps.pool.get(SIDE_POOL_KEY)!;
    expect(wedged.dead).toBe(false);
    expect(wedged.proc.connectionClosed).toBe(false);

    const timedOut = await run(h, opts([user("stuck")], sideHeaders("title")));
    const errors = errorsOf(timedOut);
    expect(errors).toHaveLength(1);
    expect(at(errors).error.message).toMatch(/session\/new timed out after 50ms/);
    expect(maybeFinish(timedOut)).toBeUndefined();
    expect(h.starts()).toHaveLength(1);
    expect(h.deps.pool.get(SIDE_POOL_KEY)).toBeUndefined();
    expect(wedged.dead).toBe(true);

    const recovered = await run(h, opts([user("next")], sideHeaders("title")));
    expect(errorsOf(recovered)).toHaveLength(0);
    expect(textOf(recovered)).toBe("Fresh");
    expect(finishOf(recovered).finishReason.unified).toBe("stop");
    expect(h.starts()).toHaveLength(2);
  });

  it("respawns the side process when session/new hits EPIPE before child close", async () => {
    const h = harness({
      runs: [
        [INIT, AUTH, NEW, promptReply("One"), CLOSE],
        [INIT, AUTH, newSession("s2"), promptReply("Recovered", "s2"), CLOSE],
      ],
    });
    expect(textOf(await run(h, opts([user("one")], sideHeaders("title"))))).toBe("One");
    const warm = h.deps.pool.get(SIDE_POOL_KEY)!;
    const stdin = warm.proc["conn"]["output"];
    let deadAtEpipe: boolean | undefined;
    let closedAtEpipe: boolean | undefined;
    vi.spyOn(stdin, "write").mockImplementationOnce(() => {
      stdin.emit("error", Object.assign(new Error("write EPIPE"), { code: "EPIPE" }));
      deadAtEpipe = warm.dead;
      closedAtEpipe = warm.proc.connectionClosed;
      return false;
    });

    const second = await run(h, opts([user("two")], sideHeaders("title")));
    expect(deadAtEpipe).toBe(false);
    expect(closedAtEpipe).toBe(true);
    expect(errorsOf(second)).toHaveLength(0);
    expect(textOf(second)).toBe("Recovered");
    expect(finishOf(second).finishReason.unified).toBe("stop");
    expect(h.starts()).toHaveLength(2);
    expect(warm.dead).toBe(true);
    expect(h.deps.pool.get(SIDE_POOL_KEY)).not.toBe(warm);
  });

  it("releases a dead pooled side process if still present before acquire", async () => {
    const h = harness({
      runs: [
        [INIT, AUTH, NEW, promptReply("One"), CLOSE],
        [INIT, AUTH, newSession("s2"), promptReply("Two", "s2"), CLOSE],
      ],
    });
    expect(textOf(await run(h, opts([user("one")], sideHeaders("title"))))).toBe("One");
    const warm = h.deps.pool.get(SIDE_POOL_KEY)!;
    warm.dead = true;
    const second = await run(h, opts([user("two")], sideHeaders("title")));
    expect(errorsOf(second)).toHaveLength(0);
    expect(textOf(second)).toBe("Two");
    expect(h.starts()).toHaveLength(2);
  });

  it("releases the side pool slot on mid-turn crash and recovers on the next side call", async () => {
    const h = harness({
      runs: [
        [INIT, AUTH, NEW, { expect: "session/prompt", stderr: "side crash", exit: 1 }],
        [INIT, AUTH, newSession("s2"), promptReply("ok", "s2"), CLOSE],
      ],
    });
    const failed = await run(h, opts([user("boom")], sideHeaders("title")));
    expect(errorsOf(failed)).toHaveLength(1);
    expect(at(errorsOf(failed)).error).toMatchObject({ code: "crash" });
    expect(h.deps.pool.get(SIDE_POOL_KEY)).toBeUndefined();

    const recovered = await run(h, opts([user("again")], sideHeaders("title")));
    expect(errorsOf(recovered)).toHaveLength(0);
    expect(textOf(recovered)).toBe("ok");
    expect(h.starts()).toHaveLength(2);
  });

  it("side call reports errors, closes the session, and keeps the warm process reusable", async () => {
    const h = harness([
      INIT,
      AUTH,
      NEW,
      { expect: "session/prompt", error: { code: -32603, message: "boom" } },
      CLOSE,
      newSession("s2"),
      promptReply("ok", "s2"),
      CLOSE,
    ]);
    const parts = await run(h, opts([user("hello")], {}, ""));
    expect(at(errorsOf(parts)).error.message).toBe("boom");
    await waitFor(() => h.recv("session/close").length === 1);
    expect(h.deps.pool.get(SIDE_POOL_KEY)?.dead).toBe(false);

    const next = await run(h, opts([user("retry")], {}, ""));
    expect(errorsOf(next)).toHaveLength(0);
    expect(textOf(next)).toBe("ok");
    expect(h.starts()).toHaveLength(1);
    expect(h.recv("session/close")).toHaveLength(2);
  });
});

describe("AgyLanguageModel side call cancellation", () => {
  it("aborts a side call during startup and disposes the late session", async () => {
    const { promise: gate, resolve: open } = Promise.withResolvers<void>();
    const ensurePlugin = vi.fn((): Effect.Effect<string> =>
      Effect.as(
        Effect.promise(() => gate),
        path.join(h.dir, "agy"),
      ),
    );
    const h = harness([INIT, AUTH, NEW, PROMPT_OK, CLOSE], {
      deps: { ensurePlugin },
    });
    let lateLive: LiveSession | undefined;
    let disposeDone: Promise<void> | undefined;
    const origDispose = LiveSession.prototype.dispose;
    const disposeSpy = vi.spyOn(LiveSession.prototype, "dispose").mockImplementation(function (this: LiveSession) {
      lateLive = this;
      disposeDone = origDispose.call(this);
      return disposeDone;
    });
    let pending: Promise<LanguageModelV3StreamPart[]> | undefined;
    onTestFinished(async () => {
      open();
      try {
        if (pending) await pending;
        if (disposeDone) await disposeDone;
      } finally {
        disposeSpy.mockRestore();
      }
    });

    const ac = new AbortController();
    pending = run(h, opts([user("hello")], { abortSignal: ac.signal }, ""));
    await waitFor(() => ensurePlugin.mock.calls.length === 1);
    ac.abort(new Error("abort startup"));

    const raced = await Promise.race([
      pending.then((parts) => ({ kind: "settled" as const, parts })),
      new Promise<{ kind: "hung" }>((resolve) => setTimeout(() => resolve({ kind: "hung" }), 100)),
    ]);
    expect(raced.kind).toBe("settled");
    if (raced.kind !== "settled") return;
    expect(errorsOf(raced.parts).map((e) => e.error.message)).toEqual(["abort startup"]);
    expect(maybeFinish(raced.parts)).toBeUndefined();

    open();
    await waitFor(() => disposeSpy.mock.calls.length === 1);
    await disposeDone!;
    expect(lateLive!.dead).toBe(true);
    expect(lateLive!.bridge).toBeUndefined();
    expect(h.deps.pool.get(SIDE_POOL_KEY)).toBeUndefined();
    expect(h.recv("session/prompt")).toHaveLength(0);
  });

  it("swallows a rejection when late side-call disposal fails after abort", async () => {
    const { promise: gate, resolve: open } = Promise.withResolvers<void>();
    const ensurePlugin = vi.fn((): Effect.Effect<string> =>
      Effect.as(
        Effect.promise(() => gate),
        path.join(h.dir, "agy"),
      ),
    );
    const h = harness([INIT, AUTH, NEW, PROMPT_OK, CLOSE], {
      deps: { ensurePlugin },
    });
    const unhandled = trackUnhandledRejections();

    const { promise: disposeSeen, resolve: disposeAttempted } = Promise.withResolvers<void>();
    const origDispose = LiveSession.prototype.dispose;
    const disposeSpy = vi.spyOn(LiveSession.prototype, "dispose").mockImplementation(async function (
      this: LiveSession,
    ) {
      await origDispose.call(this);
      disposeAttempted();
      throw new Error("late dispose failed");
    });

    let pending: Promise<LanguageModelV3StreamPart[]> | undefined;
    onTestFinished(async () => {
      open();
      try {
        if (pending) await pending;
      } finally {
        disposeSpy.mockRestore();
      }
    });

    const ac = new AbortController();
    pending = run(h, opts([user("hello")], { abortSignal: ac.signal }, ""));
    await waitFor(() => ensurePlugin.mock.calls.length === 1);
    ac.abort(new Error("abort startup"));

    const parts = await pending;
    expect(errorsOf(parts).map((e) => e.error.message)).toEqual(["abort startup"]);

    open();
    await disposeSeen;
    await new Promise((r) => setTimeout(r, 30));
    expect(unhandled).toEqual([]);
    expect(h.deps.pool.get(SIDE_POOL_KEY)).toBeUndefined();
  });

  it("aborting a side call while auth is in flight errors without starting agy", async () => {
    const { promise: authGate, resolve: resolveAuth } = Promise.withResolvers<void>();
    const auth = vi.fn(() =>
      Effect.promise(async () => {
        await authGate;
        return { method: "oauth-personal" as const, identity: "none" };
      }),
    );
    const h = harness([INIT, AUTH, NEW, PROMPT_OK, CLOSE], {
      deps: { auth },
    });
    onTestFinished(() => resolveAuth());
    const ac = new AbortController();
    const pending = run(h, opts([user("hello")], { abortSignal: ac.signal }, ""));
    await waitFor(() => auth.mock.calls.length === 1);
    ac.abort(new Error("abort auth"));
    resolveAuth();
    const parts = await pending;
    expect(errorsOf(parts).map((e) => e.error.message)).toEqual(["abort auth"]);
    expect(maybeFinish(parts)).toBeUndefined();
    expect(h.starts()).toHaveLength(0);
  });

  it("aborting a side call during auth-change disposal releases the pending slot and disposes the late session", async () => {
    let auth: AgyAuth = {
      method: "oauth-personal",
      identity: "oauth:1",
    };
    const h = harness(
      {
        runs: [
          [INIT, AUTH, NEW, promptReply("First"), CLOSE],
          [INIT, AUTH, newSession("s2"), PROMPT_OK, CLOSE],
        ],
      },
      { deps: { auth: () => Effect.succeed(auth) } },
    );
    expect(textOf(await run(h, opts([user("one")], sideHeaders("title"))))).toBe("First");
    const firstWarm = h.deps.pool.get(SIDE_POOL_KEY)!;

    const { promise: oldDisposeGate, resolve: releaseOldDispose } = Promise.withResolvers<void>();
    const origDispose = LiveSession.prototype.dispose;
    let disposeCalls = 0;
    let secondLive: LiveSession | undefined;
    const disposeSpy = vi.spyOn(LiveSession.prototype, "dispose").mockImplementation(async function (
      this: LiveSession,
    ) {
      disposeCalls++;
      if (this === firstWarm) {
        await oldDisposeGate;
        return origDispose.call(this);
      }
      secondLive = this;
      return origDispose.call(this);
    });
    onTestFinished(async () => {
      releaseOldDispose();
      disposeSpy.mockRestore();
    });

    auth = { method: "gemini-api-key", apiKey: "k-new", identity: "key:2" };
    const ac = new AbortController();
    const pending = run(h, opts([user("two")], { ...sideHeaders("title"), abortSignal: ac.signal }));
    await waitFor(() => disposeCalls === 1);
    ac.abort(new Error("abort auth swap"));

    const parts = await pending;
    expect(errorsOf(parts).map((e) => e.error.message)).toEqual(["abort auth swap"]);
    expect(h.deps.pool.get(SIDE_POOL_KEY)).toBeUndefined();

    releaseOldDispose();
    await waitFor(() => secondLive?.dead === true);
    expect(firstWarm.dead).toBe(true);
    expect(h.deps.pool.get(SIDE_POOL_KEY)).toBeUndefined();
  });

  it("aborts a side call during session/new and releases the wedged process", async () => {
    const unhandled = trackUnhandledRejections();

    const h = harness({
      runs: [
        [INIT, AUTH, NEW, promptReply("One"), CLOSE, { expect: "session/new" }],
        [INIT, AUTH, newSession("s2"), promptReply("Recovered", "s2"), CLOSE],
      ],
    });
    expect(textOf(await run(h, opts([user("one")], sideHeaders("title"))))).toBe("One");
    const firstWarm = h.deps.pool.get(SIDE_POOL_KEY)!;

    const ac = new AbortController();
    const pending = run(h, opts([user("stuck")], { ...sideHeaders("title"), abortSignal: ac.signal }));
    await waitFor(() => h.recv("session/new").length === 2);
    ac.abort(new Error("abort openSession"));

    const raced = await Promise.race([
      pending.then((parts) => ({ kind: "settled" as const, parts })),
      new Promise<{ kind: "hung" }>((resolve) => setTimeout(() => resolve({ kind: "hung" }), 150)),
    ]);
    expect(raced.kind).toBe("settled");
    if (raced.kind !== "settled") return;
    expect(errorsOf(raced.parts).map((e) => e.error.message)).toEqual(["abort openSession"]);
    expect(h.deps.pool.get(SIDE_POOL_KEY)).toBeUndefined();

    const recovered = await run(h, opts([user("next")], sideHeaders("title")));
    expect(errorsOf(recovered)).toHaveLength(0);
    expect(textOf(recovered)).toBe("Recovered");
    expect(h.starts()).toHaveLength(2);
    await firstWarm.proc.exited;
    expect(firstWarm.dead).toBe(true);
    expect(unhandled).toEqual([]);
  });

  it("serializes concurrent side calls on the warm process and lets a waiting caller abort", async () => {
    const h = harness([
      INIT,
      AUTH,
      NEW,
      { expect: "session/prompt", delayMs: 100, notify: [chunk("one")], reply: END },
      CLOSE,
      newSession("s2"),
      promptReply("two", "s2"),
      CLOSE,
    ]);
    const aborted = new AbortController();
    const [a, b, c] = await Promise.all([
      run(h, opts([user("a")], sideHeaders("title"))),
      run(h, opts([user("b")], sideHeaders("title"))),
      (async () => {
        const p = run(h, opts([user("c")], { ...sideHeaders("title"), abortSignal: aborted.signal }));
        aborted.abort(new Error("side waiter aborted"));
        return p;
      })(),
    ]);
    expect(textOf(a)).toBe("one");
    expect(textOf(b)).toBe("two");
    expect(errorsOf(c).map((e) => e.error.message)).toEqual(["side waiter aborted"]);
    expect(h.starts()).toHaveLength(1);
    expect(h.recv("session/new")).toHaveLength(2);
    expect(h.recv("session/close")).toHaveLength(2);
  });

  async function cancelStreamingSideCall(h: Harness) {
    const { stream } = await h.model.doStream(opts([user("first")], sideHeaders("title")));
    const reader = stream.getReader();
    await readUntilText(reader);
    const warm = h.deps.pool.get(SIDE_POOL_KEY)!;
    await reader.cancel();
    return warm;
  }

  it("reuses the side process when agy settles after reader.cancel()", async () => {
    const h = harness([
      INIT,
      AUTH,
      NEW,
      { expect: "session/prompt", notify: [chunk("partial")], waitCancel: true, reply: { stopReason: "cancelled" } },
      CLOSE,
      newSession("s2"),
      promptReply("after cancel", "s2"),
      CLOSE,
    ]);
    await cancelStreamingSideCall(h);
    const next = await run(h, opts([user("second")], sideHeaders("title")));
    expect(errorsOf(next)).toHaveLength(0);
    expect(textOf(next)).toBe("after cancel");
    expect(h.starts()).toHaveLength(1);
    expect(h.recv("session/cancel")).toHaveLength(1);
    expect(h.recv("session/close")).toHaveLength(2);
  });

  it("replaces the side process when agy ignores cancellation", async () => {
    const h = harness(
      {
        runs: [
          [INIT, AUTH, NEW, { expect: "session/prompt", notify: [chunk("stuck")] }],
          [INIT, AUTH, newSession("s2"), promptReply("fresh", "s2"), CLOSE],
        ],
      },
      { deps: { cancelSettleTimeoutMs: 60 } },
    );
    const firstWarm = await cancelStreamingSideCall(h);
    const next = await run(h, opts([user("second")], sideHeaders("title")));
    expect(errorsOf(next)).toHaveLength(0);
    expect(textOf(next)).toBe("fresh");
    expect(firstWarm.dead).toBe(true);
    expect(h.starts()).toHaveLength(2);
    expect(h.deps.log).toHaveBeenCalledWith("warn", expect.stringContaining("did not settle"));
  });

  it("aborts mid-side-call via abortSignal with a single cancel and preserves the warm process", async () => {
    const h = harness([
      INIT,
      AUTH,
      NEW,
      { expect: "session/prompt", notify: [chunk("partial")], waitCancel: true, reply: { stopReason: "cancelled" } },
      CLOSE,
      newSession("s2"),
      promptReply("next", "s2"),
      CLOSE,
    ]);
    const ac = new AbortController();
    const { stream } = await h.model.doStream(
      opts([user("first")], { ...sideHeaders("title"), abortSignal: ac.signal }),
    );
    const parts = await abortOnText(stream, ac, "stop side");
    expect(errorsOf(parts).map((e) => e.error.message)).toEqual(["stop side"]);
    expect(h.recv("session/cancel")).toHaveLength(1);
    const second = await run(h, opts([user("second")], sideHeaders("title")));
    expect(textOf(second)).toBe("next");
    expect(h.starts()).toHaveLength(1);
    expect(h.recv("session/close")).toHaveLength(2);
  });
});
