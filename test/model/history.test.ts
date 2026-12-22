import { Effect } from "effect";
import { describe, expect, it, vi } from "vitest";
import { CANCELLED_TEXT } from "../../packages/opencode/constants";
import {
  AUTH,
  abortOnText,
  assistant,
  assistantCall,
  at,
  CLOSE,
  chunk,
  END,
  errorsOf,
  finishOf,
  harness,
  INIT,
  NEW,
  newSession,
  opts,
  PROMPT_OK,
  paramsOf,
  permissionReplies,
  promptReply,
  promptTexts,
  READ_TOOL,
  readCall,
  run,
  savedRecord,
  textOf,
  toolResult,
  trackClaims,
  user,
  waitFor,
} from "./harness";

describe("AgyLanguageModel session history", () => {
  it("closes the session once and clears its state without stopping the process", async () => {
    const h = harness([INIT, AUTH, NEW, PROMPT_OK, CLOSE]);
    await run(h, opts([user("first")]));
    const live = h.deps.pool.get("ses-1")!;
    live.deferBlocks([{ type: "text", text: "deferred" }]);
    live.pending.expect({ callId: "p1", toolName: "read", input: {} });
    const claimed = live.pending.claim("read", {});

    await Effect.runPromise(live.close());
    expect(live.dead).toBe(false);
    expect(live.agySessionId).toBeUndefined();
    expect(live.currentModelId).toBeUndefined();
    expect(live.record).toBeUndefined();
    expect(live.pending.size).toBe(0);
    expect(live.takeDeferredBlocks()).toEqual([]);
    expect(await claimed).toEqual({ text: CANCELLED_TEXT, isError: true });
    expect(h.recv("session/close")).toHaveLength(1);

    await Effect.runPromise(live.close());
    expect(h.recv("session/close")).toHaveLength(1);
  });

  it("opens a new agy session in the same process when history is edited", async () => {
    const h = harness([INIT, AUTH, NEW, PROMPT_OK, CLOSE, newSession("s2"), PROMPT_OK]);
    await run(h, opts([user("first")]));
    await run(h, opts([user("edited"), assistant("x"), user("next")]));
    expect(h.starts()).toHaveLength(1);
    expect(paramsOf(h, "session/close")).toEqual({ sessionId: "s1" });
    expect(paramsOf(h, "session/prompt", 1).sessionId).toBe("s2");
    expect((await savedRecord(h)).agySessionId).toBe("s2");
  });

  it("clears stale tool calls and late results before opening a new session", async () => {
    const h = harness([
      INIT,
      AUTH,
      NEW,
      {
        expect: "session/prompt",
        callMcp: readCall("t1", "a"),
        notifyAfter: [chunk("done")],
        reply: END,
      },
      CLOSE,
      newSession("s2"),
      { expect: "session/prompt", toolCall: { toolCallId: "t1" }, reply: END },
    ]);
    const history = [user("read a")];
    await run(h, opts(history, { tools: [READ_TOOL] }));
    await run(
      h,
      opts([...history, assistantCall("t1", { path: "a" }), toolResult("t1", "file A")], { tools: [READ_TOOL] }),
    );
    const live = h.deps.pool.get("ses-1")!;
    live.deferBlocks([]);
    live.deferBlocks([{ type: "text", text: "stale steer" }]);
    live.pending.expect({ callId: "stale-pending", toolName: "read", input: { path: "p" } });
    const claimedPending = live.pending.claim("read", { path: "p" });
    live.pending.expect({ callId: "stale-late", toolName: "read", input: { path: "l" } });
    live.pending.abandon("read", { path: "l" });
    live.pending.resolve("stale-late", { text: "stale late", isError: false });

    await Effect.runPromise(live.open());

    expect(live.takeDeferredBlocks()).toEqual([]);
    const pendingResult = await Promise.race([
      claimedPending,
      new Promise<"hung">((resolve) => setTimeout(() => resolve("hung"), 50)),
    ]);
    expect(pendingResult).toEqual({ text: CANCELLED_TEXT, isError: true });
    expect(live.pending.size).toBe(0);
    expect(live.pending.takeLateResults()).toEqual([]);

    const turn = await Effect.runPromise(live.startTurn([{ type: "text", text: "fresh" }]));
    await Effect.runPromise(turn.done);
    await waitFor(() => permissionReplies(h).length === 2);
    expect(h.deps.log).toHaveBeenCalledWith("warn", "agy-acp: rejected agy tool (unknown) (call t1)");
  });

  it("does not retain the previous session or history when session/new fails", async () => {
    const h = harness([
      INIT,
      AUTH,
      NEW,
      PROMPT_OK,
      CLOSE,
      { expect: "session/new", error: { code: -32603, message: "newSession failed" } },
    ]);
    await run(h, opts([user("first")]));
    const live = h.deps.pool.get("ses-1")!;
    expect(live.agySessionId).toBe("s1");
    expect(live.currentModelId).toBe("m1");
    expect(live.record).toBeDefined();

    await expect(Effect.runPromise(live.open())).rejects.toThrow("newSession failed");
    expect(h.recv("session/close")).toHaveLength(1);
    expect(live.agySessionId).toBeUndefined();
    expect(live.currentModelId).toBeUndefined();
    expect(live.record).toBeUndefined();

    await Effect.runPromise(live.selectModel("claude-sonnet-4-6"));
    expect(live.config.session.modelId).toBe("claude-sonnet-4-6");
    expect(live.currentModelId).toBeUndefined();
    expect(h.recv("session/set_model")).toHaveLength(0);
  });
});

describe("AgyLanguageModel restart and replay", () => {
  it("recovers from a mid-turn crash", async () => {
    const h = harness({
      runs: [
        [INIT, AUTH, NEW, { expect: "session/prompt", notify: [chunk("par")], stderr: "segfault", exit: 1 }],
        [INIT, AUTH, NEW, PROMPT_OK],
      ],
    });
    const parts = await run(h, opts([user("go")]));
    const errors = errorsOf(parts);
    expect(errors).toHaveLength(1);
    expect(at(errors).error.message).toContain("segfault");
    expect(at(errors).error).toMatchObject({ code: "crash" });
    expect(h.deps.pool.get("ses-1")).toBeUndefined();
    expect((await savedRecord(h)).interrupted).toBe(true);

    const second = await run(h, opts([user("go"), assistant("par"), user("retry")]));
    expect(finishOf(second).finishReason.unified).toBe("stop");
    const starts = h.starts();
    expect(starts).toHaveLength(2);
    expect(at(starts).env.AGY_ACP_BRIDGE_URL).not.toBe(at(starts, 1).env.AGY_ACP_BRIDGE_URL);
    const prompts = promptTexts(h);
    expect(prompts[1]![0]).toContain("<conversation-checkpoint>");
    expect(prompts[1]![1]).toBe("retry");
  });

  it("does not send an empty checkpoint after an interruption", async () => {
    const h = harness([INIT, AUTH, NEW, PROMPT_OK]);
    const history = [user("hi")];
    await run(h, opts(history));
    const record = await savedRecord(h);
    await Effect.runPromise(h.deps.store.set("ses-1", { ...record, interrupted: true }));
    const parts = await run(h, opts(history));
    expect(finishOf(parts).finishReason.unified).toBe("stop");
    expect(h.recv("session/prompt")).toHaveLength(1);
  });

  it("resumes the stored agy session when the process died while idle", async () => {
    const h = harness({
      runs: [
        [INIT, AUTH, NEW, PROMPT_OK],
        [INIT, AUTH, { expect: "session/resume", reply: { models: NEW.reply.models } }, PROMPT_OK],
      ],
    });
    const history = [user("hi")];
    await run(h, opts(history));
    const live = h.deps.pool.get("ses-1")!;
    await live.proc.dispose();
    await run(h, opts([...history, assistant("a"), user("again")]));
    expect(h.starts()).toHaveLength(2);
    expect(paramsOf(h, "session/resume").sessionId).toBe("s1");
    expect(h.recv("session/new")).toHaveLength(1);
    expect(promptTexts(h)[1]).toEqual(["again"]);
    expect((await savedRecord(h)).agySessionId).toBe("s1");
  });

  it("opens a new session and replays history when resume fails", async () => {
    const h = harness({
      runs: [
        [INIT, AUTH, NEW, PROMPT_OK],
        [
          INIT,
          AUTH,
          { expect: "session/resume", error: { code: -32602, message: "unknown session" } },
          newSession("s2"),
          PROMPT_OK,
        ],
      ],
    });
    const history = [user("hi")];
    await run(h, opts(history));
    const live = h.deps.pool.get("ses-1")!;
    await live.proc.dispose();
    await run(h, opts([...history, assistant("a"), user("again")]));
    expect(h.starts()).toHaveLength(2);
    expect(promptTexts(h)[1]![0]).toContain("<conversation-checkpoint>");
    expect((await savedRecord(h)).agySessionId).toBe("s2");
  });

  it("closes the bridge and frees the process slot on idle timeout", async () => {
    const h = harness([INIT, AUTH, NEW, PROMPT_OK], {
      // Long enough that the session is still pooled after run() under coverage load.
      deps: { idleTimeoutMs: 1000, bridgeConnectTimeoutMs: 2000 },
    });
    await run(h, opts([user("hi")], { tools: [READ_TOOL] }));
    const live = h.deps.pool.get("ses-1")!;
    live.pending.expect({ callId: "x", toolName: "read", input: { path: "a" } });
    const claimed = live.pending.claim("read", { path: "a" });
    await live.proc.exited;
    expect(await claimed).toEqual({ text: CANCELLED_TEXT, isError: true });
    await vi.waitFor(async () => {
      await expect(fetch(live.bridge!.url, { method: "POST" })).rejects.toThrow();
    });
    expect(live.dead).toBe(true);
    await waitFor(() => h.deps.pool.get("ses-1") === undefined);
    const late = vi.fn();
    live.onDead(late);
    expect(late).toHaveBeenCalledTimes(1);
  });
});

describe("AgyLanguageModel interrupted turn recovery", () => {
  it("resumes after restart and replays from the first deferred user message", async () => {
    const waitForClaims = trackClaims();
    const h = harness({
      runs: [
        [
          INIT,
          AUTH,
          NEW,
          {
            expect: "session/prompt",
            callMcp: readCall("t1", "a"),
            callMcps: [readCall("t2", "b")],
            reply: END,
          },
        ],
        [INIT, AUTH, { expect: "session/resume", reply: { models: NEW.reply.models } }, promptReply("resumed")],
      ],
    });
    const h1 = [user("read a")];
    await run(h, opts(h1, { tools: [READ_TOOL] }));
    const live = h.deps.pool.get("ses-1")!;
    await waitForClaims(live);

    const h2 = [...h1, assistantCall("t1", { path: "a" }), toolResult("t1", "file A"), user("steer 1")];
    const second = await run(h, opts(h2, { tools: [READ_TOOL] }));
    expect(finishOf(second).finishReason.unified).toBe("tool-calls");
    expect((await savedRecord(h)).pendingTurn).toBe(true);
    expect((await savedRecord(h)).deliveredCount).toBe(3);

    await live.proc.dispose();

    const h3 = [...h2, assistantCall("t2", { path: "b" }), toolResult("t2", "file B")];
    const third = await run(h, opts(h3, { tools: [READ_TOOL] }));
    expect(errorsOf(third)).toEqual([]);
    expect(finishOf(third).finishReason.unified).toBe("stop");
    expect(h.starts()).toHaveLength(2);
    expect(h.recv("session/resume")).toHaveLength(1);
    expect(paramsOf(h, "session/resume").sessionId).toBe("s1");
    expect(h.recv("session/new")).toHaveLength(1);
    const replay = promptTexts(h)[1]!;
    expect(replay).toHaveLength(1);
    expect(replay[0]).toContain("<conversation-checkpoint>");
    expect(replay[0]).toContain("steer 1");
    expect(replay[0]).toContain("file B");
    expect(replay[0]).not.toContain("read a");
    expect(replay[0]).not.toContain("file A");
    const finalRecord = await savedRecord(h);
    expect(finalRecord?.agySessionId).toBe("s1");
    expect(finalRecord?.interrupted).toBe(false);
    expect(finalRecord?.pendingTurn).toBeUndefined();
    expect(finalRecord?.deliveredCount).toBeUndefined();
  });

  it("resumes after restart when the prompt retains the aborted input", async () => {
    const h = harness({
      runs: [
        [
          INIT,
          AUTH,
          NEW,
          PROMPT_OK,
          { expect: "session/prompt", notify: [chunk("partial")], delayMs: 0, reply: undefined },
          { expect: "session/cancel", reply: undefined },
        ],
        [INIT, AUTH, { expect: "session/resume", reply: { models: NEW.reply.models } }, promptReply("recovered")],
      ],
    });
    const h1 = [user("remember alpha")];
    await run(h, opts(h1));
    const h2 = [...h1, { role: "assistant" as const, content: [{ type: "text" as const, text: "a" }] }, user("turn B")];
    const ac = new AbortController();
    const { stream } = await h.model.doStream(opts(h2, { abortSignal: ac.signal }));
    const aborted = await abortOnText(stream, ac, "stop");
    expect(errorsOf(aborted)).toHaveLength(1);
    expect((await savedRecord(h)).interrupted).toBe(true);
    await h.deps.pool.get("ses-1")!.proc.dispose();

    const h3 = [
      ...h2,
      { role: "assistant" as const, content: [{ type: "text" as const, text: "partial" }] },
      user("follow up after interrupt"),
    ];
    const third = await run(h, opts(h3));
    expect(errorsOf(third)).toEqual([]);
    expect(finishOf(third).finishReason.unified).toBe("stop");
    expect(textOf(third)).toBe("recovered");
    expect(h.recv("session/resume")).toHaveLength(1);
    expect(paramsOf(h, "session/resume").sessionId).toBe("s1");
    expect(h.recv("session/new")).toHaveLength(1);
    const catchUp = promptTexts(h)[2]!;
    expect(catchUp).toHaveLength(1);
    expect(catchUp[0]).toContain("<conversation-checkpoint>");
    expect(catchUp[0]).toContain("follow up after interrupt");
    expect(catchUp[0]).not.toContain("remember alpha");
    expect((await savedRecord(h)).interrupted).toBe(false);
  });

  it.each(["restart", "warm"])(
    "does not resume an interrupted session when the user edits the aborted turn (%s)",
    async (mode) => {
      const first = [
        INIT,
        AUTH,
        NEW,
        PROMPT_OK,
        { expect: "session/prompt", notify: [chunk("partial")], waitCancel: true, reply: { stopReason: "cancelled" } },
      ];
      const fresh = [newSession("s2"), promptReply("fresh C", "s2")];
      const h = harness(mode === "warm" ? [...first, CLOSE, ...fresh] : { runs: [first, [INIT, AUTH, ...fresh]] });
      const h1 = [user("remember alpha")];
      await run(h, opts(h1));
      const h2 = [
        ...h1,
        { role: "assistant" as const, content: [{ type: "text" as const, text: "a" }] },
        user("discarded B"),
      ];
      const ac = new AbortController();
      const { stream } = await h.model.doStream(opts(h2, { abortSignal: ac.signal }));
      await abortOnText(stream, ac, "stop");
      if (mode === "restart") await h.deps.pool.get("ses-1")!.proc.dispose();

      const hEdited = [
        ...h1,
        { role: "assistant" as const, content: [{ type: "text" as const, text: "a" }] },
        user("replacement C"),
      ];
      const third = await run(h, opts(hEdited));
      expect(errorsOf(third)).toEqual([]);
      expect(finishOf(third).finishReason.unified).toBe("stop");
      expect(textOf(third)).toBe("fresh C");
      expect(h.starts()).toHaveLength(mode === "warm" ? 1 : 2);
      expect(h.recv("session/resume")).toHaveLength(0);
      expect(h.recv("session/new")).toHaveLength(2);
      const replay = promptTexts(h)[2]!;
      expect(replay[0]).toContain("remember alpha");
      expect(replay.join("\n")).toContain("replacement C");
      expect(replay.join("\n")).not.toContain("discarded B");
      expect((await savedRecord(h)).agySessionId).toBe("s2");
    },
  );

  it.each(["restored", "expired"])(
    "recovers a pending tool result after aborting during session/resume (%s)",
    async (mode) => {
      const restored = mode === "restored";
      const sessionId = restored ? "s1" : "s2";
      const h = harness({
        runs: [
          [
            INIT,
            AUTH,
            NEW,
            {
              expect: "session/prompt",
              callMcp: readCall("t1", "a"),
              reply: END,
            },
          ],
          [
            INIT,
            AUTH,
            {
              expect: "session/resume",
              delayMs: 120,
              ...(restored
                ? { reply: { models: NEW.reply.models } }
                : { error: { code: -32002, message: "expired session" } }),
            },
            ...(restored ? [] : [{ ...NEW, reply: { ...NEW.reply, sessionId } }]),
            {
              expect: "session/prompt",
              notify: [chunk("recovered after retry", "agent_message_chunk", sessionId)],
              reply: END,
            },
          ],
        ],
      });
      const h1 = [user("read a")];
      await run(h, opts(h1, { tools: [READ_TOOL] }));
      expect((await savedRecord(h)).pendingTurn).toBe(true);
      await h.deps.pool.get("ses-1")!.proc.dispose();

      const h2 = [...h1, assistantCall("t1", { path: "a" }), toolResult("t1", "file A")];
      const ac = new AbortController();
      const pending = run(h, opts(h2, { tools: [READ_TOOL], abortSignal: ac.signal }));
      await waitFor(() => h.recv("session/resume").length === 1);
      ac.abort(new Error("cancel during resume"));
      expect(errorsOf(await pending).map(({ error }) => error.message)).toEqual(["cancel during resume"]);

      const retried = await run(h, opts(h2, { tools: [READ_TOOL] }));
      expect(errorsOf(retried)).toEqual([]);
      expect(finishOf(retried).finishReason.unified).toBe("stop");
      expect(textOf(retried)).toBe("recovered after retry");
      expect(h.recv("session/resume")).toHaveLength(1);
      expect(h.recv("session/new")).toHaveLength(restored ? 1 : 2);
      expect(h.recv("session/prompt")).toHaveLength(2);
      const replay = promptTexts(h)[1]![0]!;
      expect(replay).toContain("file A");
      expect(replay.includes("read a")).toBe(!restored);
      expect((await savedRecord(h)).agySessionId).toBe(sessionId);
    },
  );

  it("falls back to full replay for legacy pendingTurn records lacking deliveredCount", async () => {
    const h = harness({
      runs: [
        [
          INIT,
          AUTH,
          NEW,
          {
            expect: "session/prompt",
            callMcp: readCall("t1", "a"),
            reply: END,
          },
        ],
        [INIT, AUTH, newSession("s2"), promptReply("legacy replay", "s2")],
      ],
    });
    const h1 = [user("read a")];
    await run(h, opts(h1, { tools: [READ_TOOL] }));
    const saved = await savedRecord(h);
    const { deliveredCount: _drop, ...legacy } = saved;
    await Effect.runPromise(h.deps.store.set("ses-1", legacy));
    await h.deps.pool.get("ses-1")!.proc.dispose();

    const h2 = [...h1, assistantCall("t1", { path: "a" }), toolResult("t1", "file A")];
    const second = await run(h, opts(h2, { tools: [READ_TOOL] }));
    expect(errorsOf(second)).toEqual([]);
    expect(textOf(second)).toBe("legacy replay");
    expect(h.recv("session/resume")).toHaveLength(0);
    expect(h.recv("session/new")).toHaveLength(2);
    expect(promptTexts(h)[1]![0]).toContain("read a");
    expect(promptTexts(h)[1]![0]).toContain("file A");
  });

  it("preserves trailing user image attachments when recovering a pendingTurn session", async () => {
    const h = harness({
      runs: [
        [
          INIT,
          AUTH,
          NEW,
          {
            expect: "session/prompt",
            callMcp: readCall("t1", "a"),
            reply: END,
          },
        ],
        [INIT, AUTH, { expect: "session/resume", reply: { models: NEW.reply.models } }, promptReply("saw image")],
      ],
    });
    const h1 = [user("read a")];
    await run(h, opts(h1, { tools: [READ_TOOL] }));
    await h.deps.pool.get("ses-1")!.proc.dispose();

    const pngBytes = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a]);
    const h2 = [
      ...h1,
      assistantCall("t1", { path: "a" }),
      toolResult("t1", "file A"),
      {
        role: "user" as const,
        content: [
          { type: "text" as const, text: "inspect this screenshot" },
          { type: "file" as const, mediaType: "image/png", data: pngBytes },
        ],
      },
    ];
    const second = await run(h, opts(h2, { tools: [READ_TOOL] }));
    expect(errorsOf(second)).toEqual([]);
    expect(textOf(second)).toBe("saw image");
    expect(h.recv("session/resume")).toHaveLength(1);
    const outgoing = h.recv("session/prompt")[1]!.message.params.prompt as Array<Record<string, unknown>>;
    expect(outgoing[0]).toEqual({ type: "text", text: expect.stringContaining("file A") });
    expect(outgoing).toContainEqual({ type: "text", text: "inspect this screenshot" });
    expect(outgoing).toContainEqual({
      type: "image",
      mimeType: "image/png",
      data: Buffer.from(pngBytes).toString("base64"),
    });
  });

  it("preserves resumed messageHashes if aborted during the first recovery prompt", async () => {
    const h = harness({
      runs: [
        [INIT, AUTH, NEW, PROMPT_OK],
        [
          INIT,
          AUTH,
          { expect: "session/resume", reply: { models: NEW.reply.models } },
          { expect: "session/prompt", notify: [chunk("partial")], delayMs: 0, reply: undefined },
          { expect: "session/cancel", reply: undefined },
        ],
        [INIT, AUTH, { expect: "session/resume", reply: { models: NEW.reply.models } }, promptReply("recovered 2")],
      ],
    });
    const h1 = [user("remember alpha")];
    await run(h, opts(h1));
    await h.deps.pool.get("ses-1")!.proc.dispose();

    const h2 = [...h1, { role: "assistant" as const, content: [{ type: "text" as const, text: "a" }] }, user("turn 2")];
    const ac = new AbortController();
    const { stream } = await h.model.doStream(opts(h2, { abortSignal: ac.signal }));
    await abortOnText(stream, ac, "stop");
    const afterAbort = await savedRecord(h);
    expect(afterAbort?.interrupted).toBe(true);
    expect(afterAbort?.messageHashes).toHaveLength(1);
    await h.deps.pool.get("ses-1")!.proc.dispose();

    const third = await run(h, opts(h2));
    expect(errorsOf(third)).toEqual([]);
    expect(textOf(third)).toBe("recovered 2");
    expect(h.recv("session/resume")).toHaveLength(2);
    expect(h.recv("session/new")).toHaveLength(1);
    expect(promptTexts(h)[2]![0]).not.toContain("remember alpha");
  });

  it("falls back to a fresh session and full replay when resuming a pendingTurn session fails", async () => {
    const h = harness({
      runs: [
        [
          INIT,
          AUTH,
          NEW,
          {
            expect: "session/prompt",
            callMcp: readCall("t1", "a"),
            reply: END,
          },
        ],
        [
          INIT,
          AUTH,
          { expect: "session/resume", error: { code: -32602, message: "unknown session" } },
          newSession("s2"),
          promptReply("replayed", "s2"),
        ],
      ],
    });
    const h1 = [user("read a")];
    await run(h, opts(h1, { tools: [READ_TOOL] }));
    expect((await savedRecord(h)).pendingTurn).toBe(true);
    await h.deps.pool.get("ses-1")!.proc.dispose();

    const h2 = [...h1, assistantCall("t1", { path: "a" }), toolResult("t1", "file A")];
    const second = await run(h, opts(h2, { tools: [READ_TOOL] }));
    expect(errorsOf(second)).toEqual([]);
    expect(finishOf(second).finishReason.unified).toBe("stop");
    expect(h.recv("session/resume")).toHaveLength(1);
    expect(h.recv("session/new")).toHaveLength(2);
    const replay = promptTexts(h)[1]!;
    expect(replay[0]).toContain("<conversation-checkpoint>");
    expect(replay[0]).toContain("read a");
    expect(replay[0]).toContain("file A");
    expect((await savedRecord(h)).agySessionId).toBe("s2");
  });

  it("clears pendingTurn once a tool-calls turn settles so idle restart still uses session/resume", async () => {
    const h = harness({
      runs: [
        [
          INIT,
          AUTH,
          NEW,
          {
            expect: "session/prompt",
            callMcp: readCall("t1", "a"),
            notifyAfter: [chunk("done")],
            reply: END,
          },
        ],
        [INIT, AUTH, { expect: "session/resume", reply: { models: NEW.reply.models } }, PROMPT_OK],
      ],
    });
    const h1 = [user("read a")];
    const first = await run(h, opts(h1, { tools: [READ_TOOL] }));
    expect(finishOf(first).finishReason.unified).toBe("tool-calls");
    expect((await savedRecord(h)).pendingTurn).toBe(true);

    const h2 = [...h1, assistantCall("t1", { path: "a" }), toolResult("t1", "file A")];
    const second = await run(h, opts(h2, { tools: [READ_TOOL] }));
    expect(finishOf(second).finishReason.unified).toBe("stop");
    expect((await savedRecord(h)).pendingTurn).toBeUndefined();

    await h.deps.pool.get("ses-1")!.proc.dispose();

    const h3 = [
      ...h2,
      { role: "assistant" as const, content: [{ type: "text" as const, text: "done" }] },
      user("next"),
    ];
    const third = await run(h, opts(h3, { tools: [READ_TOOL] }));
    expect(errorsOf(third)).toEqual([]);
    expect(finishOf(third).finishReason.unified).toBe("stop");
    expect(h.starts()).toHaveLength(2);
    expect(h.recv("session/resume")).toHaveLength(1);
    expect(h.recv("session/new")).toHaveLength(1);
    expect(promptTexts(h)[1]).toEqual(["next"]);
  });
});
