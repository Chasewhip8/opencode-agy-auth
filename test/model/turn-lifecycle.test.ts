import path from "node:path";
import { type LanguageModelV3Message, type LanguageModelV3StreamPart } from "@ai-sdk/provider";
import { Effect } from "effect";
import { describe, expect, it, onTestFinished, vi } from "vitest";
import { AGY_ACP_PROVIDER_ID, CANCELLED_TEXT } from "../../packages/opencode/constants";
import { lockSession } from "../fixtures/session-lock";
import {
  AUTH,
  abortOnText,
  assistant,
  assistantCall,
  at,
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
  promptReply,
  promptTexts,
  READ_TOOL,
  readCall,
  readUntilText,
  run,
  savedRecord,
  sharedSessions,
  textDeltas,
  toolResult,
  trackClaims,
  user,
  waitFor,
} from "./harness";

const HANGING_TOOL = {
  expect: "session/prompt",
  callMcp: readCall("t1", "a"),
};

describe("AgyLanguageModel cancellation", () => {
  it("cancels a pending tool on abort and catches up on the next prompt", async () => {
    const waitForClaims = trackClaims();
    const h = harness([
      INIT,
      AUTH,
      NEW,
      {
        expect: "session/prompt",
        callMcp: readCall("t1", "a"),
        reply: { stopReason: "cancelled" },
      },
      PROMPT_OK,
    ]);
    const ac = new AbortController();
    const history = [user("read a")];
    const first = await run(h, opts(history, { tools: [READ_TOOL], abortSignal: ac.signal }));
    expect(finishOf(first).finishReason.unified).toBe("tool-calls");
    const live = h.deps.pool.get("ses-1")!;
    await waitForClaims(live);

    ac.abort();
    await waitFor(() => h.recv("session/cancel").length === 1);
    await waitFor(() => bridgeTexts(h)[0] === CANCELLED_TEXT);
    await vi.waitFor(
      async () => {
        expect((await savedRecord(h)).interrupted).toBe(true);
      },
      { timeout: 5000, interval: 10 },
    );

    const second = await run(
      h,
      opts([...history, assistantCall("t1", { path: "a" }), toolResult("t1", "A"), user("again")], {
        tools: [READ_TOOL],
      }),
    );
    expect(finishOf(second).finishReason.unified).toBe("stop");
    const prompts = promptTexts(h);
    expect(prompts).toHaveLength(2);
    expect(prompts[1]![0]).toContain("<conversation-checkpoint>");
    expect(prompts[1]![0]).toContain("again");
    expect((await savedRecord(h)).interrupted).toBe(false);
  });

  it("cancels parked turn instead of resolving pending MCP call when toolAborted is true", async () => {
    const abortedToolResult = (id: string, value: string): LanguageModelV3Message => ({
      role: "tool",
      content: [
        {
          type: "tool-result",
          toolCallId: id,
          toolName: "read",
          output: { type: "text", value },
          providerOptions: { [AGY_ACP_PROVIDER_ID]: { toolError: true, toolAborted: true } },
        },
      ],
    });

    const waitForClaims = trackClaims();
    const h1 = harness([
      INIT,
      AUTH,
      NEW,
      {
        expect: "session/prompt",
        callMcp: readCall("t1", "a"),
        reply: { stopReason: "cancelled" },
      },
      PROMPT_OK,
    ]);
    const hist1 = [user("read a")];
    const first1 = await run(h1, opts(hist1, { tools: [READ_TOOL] }));
    expect(finishOf(first1).finishReason.unified).toBe("tool-calls");
    const live1 = h1.deps.pool.get("ses-1")!;
    await waitForClaims(live1);
    const resolve1 = vi.spyOn(live1.pending, "resolve");

    const second1 = await run(
      h1,
      opts([...hist1, assistantCall("t1", { path: "a" }), abortedToolResult("t1", "Tool execution aborted")], {
        tools: [READ_TOOL],
      }),
    );
    expect(resolve1).not.toHaveBeenCalled();
    expect(h1.recv("session/cancel")).toHaveLength(1);
    expect(bridgeTexts(h1)).toEqual([CANCELLED_TEXT]);
    expect(finishOf(second1).finishReason.unified).toBe("stop");
    expect(textDeltas(second1)).toEqual(["ok"]);
    const prompts1 = promptTexts(h1);
    expect(prompts1).toHaveLength(2);
    expect(prompts1[1]).toHaveLength(1);
    expect(prompts1[1]![0]).toContain("<conversation-checkpoint>");
    expect(prompts1[1]![0]).toContain("Tool execution aborted");

    const h2 = harness([
      INIT,
      AUTH,
      NEW,
      {
        expect: "session/prompt",
        callMcp: readCall("t2", "b"),
        reply: { stopReason: "cancelled" },
      },
      PROMPT_OK,
    ]);
    const hist2 = [user("read b")];
    const first2 = await run(h2, opts(hist2, { tools: [READ_TOOL] }));
    expect(finishOf(first2).finishReason.unified).toBe("tool-calls");
    const live2 = h2.deps.pool.get("ses-1")!;
    await waitForClaims(live2);
    const resolve2 = vi.spyOn(live2.pending, "resolve");

    const second2 = await run(
      h2,
      opts(
        [
          ...hist2,
          assistantCall("t2", { path: "b" }),
          abortedToolResult("t2", "Tool execution aborted"),
          user("skip that file"),
        ],
        { tools: [READ_TOOL] },
      ),
    );
    expect(resolve2).not.toHaveBeenCalled();
    expect(h2.recv("session/cancel")).toHaveLength(1);
    expect(bridgeTexts(h2)).toEqual([CANCELLED_TEXT]);
    expect(finishOf(second2).finishReason.unified).toBe("stop");
    expect(textDeltas(second2)).toEqual(["ok"]);
    const prompts2 = promptTexts(h2);
    expect(prompts2).toHaveLength(2);
    expect(prompts2[1]).toHaveLength(2);
    expect(prompts2[1]![0]).toContain("<conversation-checkpoint>");
    expect(prompts2[1]![0]).toContain("Tool execution aborted");
    expect(prompts2[1]![1]).toBe("skip that file");
  });

  it("aborts mid-stream with an error part", async () => {
    const h = harness([
      INIT,
      AUTH,
      NEW,
      { expect: "session/prompt", notify: [chunk("partial")], delayMs: 0, reply: undefined },
      { expect: "session/cancel", reply: undefined },
    ]);
    const ac = new AbortController();
    const { stream } = await h.model.doStream(opts([user("go")], { abortSignal: ac.signal }));
    const parts = await abortOnText(stream, ac, "stop now");
    expect(errorsOf(parts)).toHaveLength(1);
    expect(at(errorsOf(parts)).error.message).toBe("stop now");
    await waitFor(() => h.recv("session/cancel").length === 1);
    expect((await savedRecord(h)).interrupted).toBe(true);
  });

  it("errors immediately when the signal is already aborted", async () => {
    const h = harness([INIT, AUTH, NEW]);
    const ac = new AbortController();
    ac.abort();
    const parts = await run(h, opts([user("go")], { abortSignal: ac.signal }));
    expect(errorsOf(parts)).toHaveLength(1);
    expect(h.recv("session/prompt")).toHaveLength(0);
  });

  it("restarts and replays history if agy ignores session/cancel", async () => {
    const waitForClaims = trackClaims();
    const h = harness(
      {
        runs: [
          [INIT, AUTH, NEW, HANGING_TOOL],
          [INIT, AUTH, NEW, promptReply("fresh")],
        ],
      },
      { deps: { cancelSettleTimeoutMs: 100 } },
    );
    const history = [user("read a")];
    await run(h, opts(history, { tools: [READ_TOOL] }));
    const first = h.deps.pool.get("ses-1")!;
    await waitForClaims(first);

    const parts = await run(
      h,
      opts([...history, assistantCall("t1", { path: "a" }), user("never mind")], { tools: [READ_TOOL] }),
    );
    expect(errorsOf(parts)).toEqual([]);
    expect(textDeltas(parts)).toEqual(["fresh"]);
    expect(finishOf(parts).finishReason.unified).toBe("stop");
    expect(h.recv("session/cancel")).toHaveLength(1);
    expect(first.dead).toBe(true);
    expect(h.starts()).toHaveLength(2);
    const replay = promptTexts(h)[1]!;
    expect(replay[0]).toContain("<conversation-checkpoint>");
    expect(replay[1]).toBe("never mind");
    expect(h.deps.log).toHaveBeenCalledWith("warn", expect.stringContaining("did not settle"));
  });

  it("allows abort while waiting for a cancelled turn to settle", async () => {
    const waitForClaims = trackClaims();
    const h = harness([INIT, AUTH, NEW, HANGING_TOOL], { deps: { cancelSettleTimeoutMs: 60_000 } });
    const history = [user("read a")];
    await run(h, opts(history, { tools: [READ_TOOL] }));
    const live = h.deps.pool.get("ses-1")!;
    await waitForClaims(live);

    const ac = new AbortController();
    const pending = run(
      h,
      opts([...history, assistantCall("t1", { path: "a" }), user("stop")], {
        tools: [READ_TOOL],
        abortSignal: ac.signal,
      }),
    );
    await waitFor(() => h.recv("session/cancel").length === 1);
    ac.abort(new Error("user pressed esc"));
    const parts = await pending;
    expect(errorsOf(parts).map((e) => e.error.message)).toEqual(["user pressed esc"]);
    expect(parts.some((p) => p.type === "finish")).toBe(false);
    expect(h.deps.pool.get("ses-1")).toBe(live);
    expect(live.dead).toBe(false);
    expect(h.starts()).toHaveLength(1);
    expect(h.recv("session/prompt")).toHaveLength(1);
  });

  it("a cancelled stream releases the session for the next call", async () => {
    const h = harness(
      {
        runs: [
          [INIT, AUTH, NEW, { expect: "session/prompt", notify: [chunk("partial")] }],
          [INIT, AUTH, NEW, promptReply("again")],
        ],
      },
      { deps: { cancelSettleTimeoutMs: 100 } },
    );
    const { stream } = await h.model.doStream(opts([user("a")]));
    const reader = stream.getReader();
    await readUntilText(reader);
    await reader.cancel();
    const parts = await run(h, opts([user("a")]));
    expect(textDeltas(parts)).toEqual(["again"]);
    expect(h.starts()).toHaveLength(2);
  });

  it("keeps the session locked if the reader cancels during startup", async () => {
    const { promise: gate, resolve: open } = Promise.withResolvers<void>();
    const ensurePlugin = vi.fn((): Effect.Effect<string> =>
      Effect.as(
        Effect.promise(() => gate),
        path.join(h.dir, "agy"),
      ),
    );
    const h = harness([INIT, AUTH, NEW, PROMPT_OK], { deps: { ensurePlugin } });
    onTestFinished(() => open());
    const { stream } = await h.model.doStream(opts([user("a")]));
    await waitFor(() => ensurePlugin.mock.calls.length > 0);
    await stream.cancel();
    const probe = lockSession(h.deps.pool, "ses-1", undefined);
    const state = await Promise.race([
      probe.then(() => "acquired"),
      new Promise((resolve) => setTimeout(() => resolve("waiting"), 80)),
    ]);
    expect(state).toBe("waiting");
    open();
    const release = await probe;
    expect(release).toBeTypeOf("function");
    release!();
  });
});

describe("AgyLanguageModel concurrent streams", () => {
  it("isolates concurrent sessions", async () => {
    const { pool, store } = sharedSessions();
    const steps = (text: string) => [
      INIT,
      AUTH,
      NEW,
      {
        expect: "session/prompt",
        callMcp: readCall("t1", "a"),
        notifyAfter: [chunk(text)],
        reply: END,
      },
    ];
    const a = harness(steps("from A"), { pool, store });
    const b = harness(steps("from B"), { pool, store });
    const [pa, pb] = await Promise.all([
      run(a, opts([user("A asks")], { tools: [READ_TOOL] }, "ses-A")),
      run(b, opts([user("B asks")], { tools: [READ_TOOL] }, "ses-B")),
    ]);
    expect(finishOf(pa).finishReason.unified).toBe("tool-calls");
    expect(finishOf(pb).finishReason.unified).toBe("tool-calls");
    expect(at(a.starts()).env.AGY_ACP_BRIDGE_URL).not.toBe(at(b.starts()).env.AGY_ACP_BRIDGE_URL);
    expect(promptTexts(a)).toEqual([["A asks"]]);
    expect(promptTexts(b)).toEqual([["B asks"]]);

    const resolvedA = await run(
      a,
      opts(
        [user("A asks"), assistantCall("t1", { path: "a" }), toolResult("t1", "result A")],
        { tools: [READ_TOOL] },
        "ses-A",
      ),
    );
    expect(textDeltas(resolvedA)).toEqual(["from A"]);
    expect(bridgeTexts(a)).toEqual(["result A"]);
    expect(bridgeTexts(b)).toEqual([]);
    expect(pool.get("ses-B")!.pending.size).toBe(1);

    const resolvedB = await run(
      b,
      opts(
        [user("B asks"), assistantCall("t1", { path: "a" }), toolResult("t1", "result B")],
        { tools: [READ_TOOL] },
        "ses-B",
      ),
    );
    expect(textDeltas(resolvedB)).toEqual(["from B"]);
    expect(bridgeTexts(b)).toEqual(["result B"]);
  });

  it("serializes overlapping streams for one session", async () => {
    const h = harness([
      INIT,
      AUTH,
      NEW,
      { expect: "session/prompt", delayMs: 100, notify: [chunk("one")], reply: END },
      promptReply("two"),
    ]);
    const firstHistory = [user("a")];
    const secondHistory: LanguageModelV3Message[] = [...firstHistory, assistant("one"), user("b")];
    const aborted = new AbortController();
    const [a, b, c] = await Promise.all([
      run(h, opts(firstHistory)),
      run(h, opts(secondHistory)),
      (async () => {
        const p = run(h, opts(secondHistory, { abortSignal: aborted.signal }));
        aborted.abort(new Error("waiter aborted"));
        return p;
      })(),
    ]);
    expect(textDeltas(a)).toEqual(["one"]);
    expect(finishOf(a).finishReason.unified).toBe("stop");
    expect(textDeltas(b)).toEqual(["two"]);
    expect(finishOf(b).finishReason.unified).toBe("stop");
    expect(errorsOf(c).map((e) => e.error.message)).toEqual(["waiter aborted"]);
    expect(promptTexts(h)).toEqual([["a"], ["b"]]);
    expect(h.starts()).toHaveLength(1);
  });

  it("runs different sessions concurrently", async () => {
    const { pool, store } = sharedSessions();
    const a = harness([INIT, AUTH, NEW, { expect: "session/prompt", notify: [chunk("A streaming")] }], { pool, store });
    const b = harness([INIT, AUTH, NEW, promptReply("B done")], { pool, store });
    const ac = new AbortController();
    const { stream } = await a.model.doStream(opts([user("A")], { abortSignal: ac.signal }, "ses-A"));
    const reader = stream.getReader();
    await readUntilText(reader);
    const parts = await run(b, opts([user("B")], {}, "ses-B"));
    expect(textDeltas(parts)).toEqual(["B done"]);
    expect(finishOf(parts).finishReason.unified).toBe("stop");
    ac.abort(new Error("done"));
    const rest: LanguageModelV3StreamPart[] = [];
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      rest.push(value);
    }
    expect(errorsOf(rest).map((e) => e.error.message)).toEqual(["done"]);
  });
});
