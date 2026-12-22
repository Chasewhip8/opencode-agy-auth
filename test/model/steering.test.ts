import type { LanguageModelV3Message } from "@ai-sdk/provider";
import { describe, expect, it } from "vitest";
import { CANCELLED_TEXT } from "../../packages/opencode/constants";
import {
  AUTH,
  abortOnText,
  assistantCall,
  at,
  bridgeTexts,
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
  promptReply,
  promptTexts,
  READ_TOOL,
  readCall,
  readUntilText,
  run,
  savedRecord,
  textOf,
  toolResult,
  trackClaims,
  user,
  waitFor,
} from "./harness";

describe("AgyLanguageModel steering a tool turn", () => {
  it("starts a new prompt when a user message arrives while a tool is pending", async () => {
    const waitForClaims = trackClaims();
    const h = harness([
      INIT,
      AUTH,
      NEW,
      { expect: "session/prompt", callMcp: readCall("t1", "a"), reply: { stopReason: "cancelled" } },
      PROMPT_OK,
    ]);
    const history = [user("read a")];
    await run(h, opts(history, { tools: [READ_TOOL] }));
    await waitForClaims(h.deps.pool.get("ses-1")!);
    const parts = await run(
      h,
      opts([...history, assistantCall("t1", { path: "a" }), user("never mind")], { tools: [READ_TOOL] }),
    );
    expect(finishOf(parts).finishReason.unified).toBe("stop");
    expect(h.recv("session/cancel")).toHaveLength(1);
    expect(bridgeTexts(h)).toEqual([CANCELLED_TEXT]);
    expect(promptTexts(h)[1]).toEqual(["never mind"]);
  });

  it("delivers tool result without cancelling on [tool, user] steering and sends steering as follow-up turn", async () => {
    const waitForClaims = trackClaims();
    const h = harness([
      INIT,
      AUTH,
      NEW,
      {
        expect: "session/prompt",
        callMcp: readCall("t1", "a"),
        notifyAfter: [chunk("think 1", "agent_thought_chunk"), chunk("read done")],
        reply: END,
      },
      {
        expect: "session/prompt",
        notify: [chunk("think 2", "agent_thought_chunk"), chunk("steered reply")],
        reply: END,
      },
    ]);
    const history = [user("read a")];
    const first = await run(h, opts(history, { tools: [READ_TOOL] }));
    expect(finishOf(first).finishReason.unified).toBe("tool-calls");
    await waitForClaims(h.deps.pool.get("ses-1")!);

    const second = await run(
      h,
      opts([...history, assistantCall("t1", { path: "a" }), toolResult("t1", "real file A"), user("now summarize")], {
        tools: [READ_TOOL],
      }),
    );
    expect(errorsOf(second)).toEqual([]);
    expect(finishOf(second).finishReason.unified).toBe("stop");
    expect(h.recv("session/cancel")).toHaveLength(0);
    expect(bridgeTexts(h)).toEqual(["real file A"]);
    expect(promptTexts(h)).toEqual([["read a"], ["now summarize"]]);
    expect(textOf(second)).toBe("read donesteered reply");
    const startIds = second.filter((p) => p.type === "text-start" || p.type === "reasoning-start").map((p) => p.id);
    expect(startIds).toEqual(["reasoning-0", "text-1", "t1-reasoning-0", "t1-text-1"]);
    expect(await savedRecord(h)).toMatchObject({ interrupted: false });
    expect((await savedRecord(h)).messageHashes).toHaveLength(4);
  });

  it("defers [tool, user] steering when the resumed turn emits a second tool call before settling", async () => {
    const waitForClaims = trackClaims();
    const h = harness([
      INIT,
      AUTH,
      NEW,
      {
        expect: "session/prompt",
        callMcp: readCall("t1", "a"),
        callMcps: [readCall("t2", "b")],
        notifyAfter: [chunk("both done")],
        reply: END,
      },
      promptReply("steered after both"),
    ]);
    const h1 = [user("read a")];
    const first = await run(h, opts(h1, { tools: [READ_TOOL] }));
    expect(finishOf(first).finishReason.unified).toBe("tool-calls");
    const live = h.deps.pool.get("ses-1")!;
    await waitForClaims(live);

    const h2 = [...h1, assistantCall("t1", { path: "a" }), toolResult("t1", "file A"), user("focus on b")];
    const second = await run(h, opts(h2, { tools: [READ_TOOL] }));
    expect(errorsOf(second)).toEqual([]);
    expect(finishOf(second).finishReason.unified).toBe("tool-calls");
    expect(second.find((p) => p.type === "tool-call")).toMatchObject({ toolCallId: "t2", toolName: "read" });
    expect(h.recv("session/cancel")).toHaveLength(0);
    expect(h.recv("session/prompt")).toHaveLength(1);
    await waitForClaims(live, 2);

    const h3 = [...h2, assistantCall("t2", { path: "b" }), toolResult("t2", "file B")];
    const third = await run(h, opts(h3, { tools: [READ_TOOL] }));
    expect(errorsOf(third)).toEqual([]);
    expect(finishOf(third).finishReason.unified).toBe("stop");
    expect(h.recv("session/cancel")).toHaveLength(0);
    expect(bridgeTexts(h)).toEqual(["file A", "file B"]);
    expect(promptTexts(h)).toEqual([["read a"], ["focus on b"]]);
    expect(textOf(third)).toBe("both donesteered after both");
    const startIds = third.filter((p) => p.type === "text-start").map((p) => p.id);
    expect(startIds).toEqual(["text-0", "t1-text-0"]);
  });

  it("emits unique part ids (t1-, t2-) across chained follow-up steering turns", async () => {
    const waitForClaims = trackClaims();
    const h = harness([
      INIT,
      AUTH,
      NEW,
      {
        expect: "session/prompt",
        callMcp: readCall("t1", "a"),
        notifyAfter: [chunk("after t1")],
        reply: END,
      },
      {
        expect: "session/prompt",
        callMcp: readCall("t2", "b"),
        notifyAfter: [chunk("after t2")],
        reply: END,
      },
      promptReply("final"),
    ]);
    const h1 = [user("start")];
    const first = await run(h, opts(h1, { tools: [READ_TOOL] }));
    expect(finishOf(first).finishReason.unified).toBe("tool-calls");
    const live = h.deps.pool.get("ses-1")!;
    await waitForClaims(live);

    const h2 = [...h1, assistantCall("t1", { path: "a" }), toolResult("t1", "A"), user("steer 1")];
    const second = await run(h, opts(h2, { tools: [READ_TOOL] }));
    expect(errorsOf(second)).toEqual([]);
    expect(finishOf(second).finishReason.unified).toBe("tool-calls");
    expect(second.filter((p) => p.type === "text-start").map((p) => p.id)).toEqual(["text-0"]);
    await waitForClaims(live, 2);

    const h3 = [...h2, assistantCall("t2", { path: "b" }), toolResult("t2", "B"), user("steer 2")];
    const third = await run(h, opts(h3, { tools: [READ_TOOL] }));
    expect(errorsOf(third)).toEqual([]);
    expect(finishOf(third).finishReason.unified).toBe("stop");
    expect(h.recv("session/cancel")).toHaveLength(0);
    expect(bridgeTexts(h)).toEqual(["A", "B"]);
    expect(promptTexts(h)).toEqual([["start"], ["steer 1"], ["steer 2"]]);
    expect(textOf(third)).toBe("after t2final");
    const startIds = third.filter((p) => p.type === "text-start").map((p) => p.id);
    expect(startIds).toEqual(["t1-text-0", "t2-text-0"]);
  });

  it("preserves recorded deferred blocks across violation and catch-up, skips unrecorded steering, and clears on changed or dispose", async () => {
    const waitForClaims = trackClaims();
    const h = harness([
      INIT,
      AUTH,
      NEW,
      {
        expect: "session/prompt",
        callMcp: readCall("t1", "a"),
        callMcps: [readCall("t2", "b")],
        toolCall: { name: "run_command", toolCallId: "bad-1", rawInput: { cmd: "ls" } },
        reply: { stopReason: "cancelled" },
      },
      promptReply("recovered"),
      CLOSE,
      newSession("s2"),
      promptReply("rewritten", "s2"),
    ]);
    const h1 = [user("read a")];
    const first = await run(h, opts(h1, { tools: [READ_TOOL] }));
    expect(finishOf(first).finishReason.unified).toBe("tool-calls");
    const live = h.deps.pool.get("ses-1")!;
    await waitForClaims(live);

    const h2 = [...h1, assistantCall("t1", { path: "a" }), toolResult("t1", "file A"), user("steer 1")];
    const second = await run(h, opts(h2, { tools: [READ_TOOL] }));
    expect(errorsOf(second)).toEqual([]);
    expect(finishOf(second).finishReason.unified).toBe("tool-calls");
    await waitForClaims(live, 2);

    const h3 = [...h2, assistantCall("t2", { path: "b" }), toolResult("t2", "file B"), user("steer 2")];
    const third = await run(h, opts(h3, { tools: [READ_TOOL] }));
    expect(errorsOf(third)).toHaveLength(1);
    expect(at(errorsOf(third)).error.message).toContain("run_command");

    const h4 = [...h3, user("recover")];
    const fourth = await run(h, opts(h4, { tools: [READ_TOOL] }));
    expect(errorsOf(fourth)).toEqual([]);
    expect(finishOf(fourth).finishReason.unified).toBe("stop");
    expect(live.takeDeferredBlocks()).toEqual([]);
    const catchUpBlocks = promptTexts(h)[1]!;
    expect(catchUpBlocks).toHaveLength(2);
    expect(catchUpBlocks[0]).toBe("steer 1");
    expect(catchUpBlocks[1]).toContain("<conversation-checkpoint>");
    expect(catchUpBlocks[1]).toContain("steer 2");
    expect(catchUpBlocks[1]).toContain("recover");
    expect(catchUpBlocks[1]).not.toContain("steer 1");

    live.deferBlocks([{ type: "text", text: "stale before rewrite" }]);
    const fifth = await run(h, opts([user("edited history")], { tools: [READ_TOOL] }));
    expect(errorsOf(fifth)).toEqual([]);
    expect(finishOf(fifth).finishReason.unified).toBe("stop");
    expect(live.takeDeferredBlocks()).toEqual([]);
    expect(promptTexts(h)[2]).toEqual(["edited history"]);

    live.deferBlocks([{ type: "text", text: "before dispose" }]);
    await live.dispose();
    expect(live.takeDeferredBlocks()).toEqual([]);
  });

  it("does not defer unrecorded steering after a violation on the first resumed step", async () => {
    const waitForClaims = trackClaims();
    const h = harness([
      INIT,
      AUTH,
      NEW,
      {
        expect: "session/prompt",
        callMcp: readCall("t1", "a"),
        toolCall: { name: "run_command", toolCallId: "bad-1", rawInput: { cmd: "ls" } },
        reply: { stopReason: "cancelled" },
      },
    ]);
    const h1 = [user("read a")];
    await run(h, opts(h1, { tools: [READ_TOOL] }));
    const live = h.deps.pool.get("ses-1")!;
    await waitForClaims(live);

    const h2 = [...h1, assistantCall("t1", { path: "a" }), toolResult("t1", "file A"), user("steer lost on violation")];
    const second = await run(h, opts(h2, { tools: [READ_TOOL] }));
    expect(errorsOf(second)).toHaveLength(1);
    expect(at(errorsOf(second)).error.message).toContain("run_command");
    expect(live.takeDeferredBlocks()).toEqual([]);
  });

  it("preserves recorded deferred blocks across abort and prepends them ahead of catch-up recovery", async () => {
    const waitForClaims = trackClaims();
    const h = harness([
      INIT,
      AUTH,
      NEW,
      {
        expect: "session/prompt",
        callMcp: readCall("t1", "a"),
        callMcps: [readCall("t2", "b")],
        notifyAfter: [chunk("partial")],
        waitCancel: true,
        reply: { stopReason: "cancelled" },
      },
      promptReply("recovered after abort"),
    ]);
    const h1 = [user("read a")];
    await run(h, opts(h1, { tools: [READ_TOOL] }));
    const live = h.deps.pool.get("ses-1")!;
    await waitForClaims(live);

    const h2 = [...h1, assistantCall("t1", { path: "a" }), toolResult("t1", "file A"), user("steer 1")];
    const second = await run(h, opts(h2, { tools: [READ_TOOL] }));
    expect(finishOf(second).finishReason.unified).toBe("tool-calls");
    await waitForClaims(live, 2);

    const ac = new AbortController();
    const h3 = [...h2, assistantCall("t2", { path: "b" }), toolResult("t2", "file B"), user("steer 2")];
    const { stream } = await h.model.doStream(opts(h3, { tools: [READ_TOOL], abortSignal: ac.signal }));
    const abortedParts = await abortOnText(stream, ac, "stop now");
    expect(errorsOf(abortedParts).map((e) => e.error.message)).toEqual(["stop now"]);

    const h4 = [...h3, user("recover")];
    const fourth = await run(h, opts(h4, { tools: [READ_TOOL] }));
    expect(errorsOf(fourth)).toEqual([]);
    expect(finishOf(fourth).finishReason.unified).toBe("stop");
    expect(h.starts()).toHaveLength(1);
    const catchUpBlocks = promptTexts(h)[1]!;
    expect(catchUpBlocks).toHaveLength(2);
    expect(catchUpBlocks[0]).toBe("steer 1");
    expect(catchUpBlocks[1]).toContain("<conversation-checkpoint>");
    expect(catchUpBlocks[1]).toContain("steer 2");
    expect(catchUpBlocks[1]).toContain("recover");
    expect(catchUpBlocks[1]).not.toContain("steer 1");
  });

  it("does not re-defer steering blocks when a resumed turn is aborted", async () => {
    const waitForClaims = trackClaims();
    const h = harness([
      INIT,
      AUTH,
      NEW,
      {
        expect: "session/prompt",
        callMcp: readCall("t1", "a"),
        notifyAfter: [chunk("partial")],
        reply: undefined,
      },
      { expect: "session/cancel", reply: undefined },
    ]);
    const h1 = [user("read a")];
    const first = await run(h, opts(h1, { tools: [READ_TOOL] }));
    expect(finishOf(first).finishReason.unified).toBe("tool-calls");
    const live = h.deps.pool.get("ses-1")!;
    await waitForClaims(live);

    const ac = new AbortController();
    const { stream } = await h.model.doStream(
      opts([...h1, assistantCall("t1", { path: "a" }), toolResult("t1", "file A"), user("steer aborted")], {
        tools: [READ_TOOL],
        abortSignal: ac.signal,
      }),
    );
    const parts = await abortOnText(stream, ac, "stop steering");
    expect(errorsOf(parts).map((e) => e.error.message)).toEqual(["stop steering"]);
    expect(live.takeDeferredBlocks()).toEqual([]);
  });
});

describe("AgyLanguageModel reader detachment", () => {
  it("cancels detached follow-up steering turn on reattach and sends steering once without duplication", async () => {
    const waitForClaims = trackClaims();
    const h = harness([
      INIT,
      AUTH,
      NEW,
      {
        expect: "session/prompt",
        callMcp: readCall("t1", "a"),
        notifyAfter: [chunk("after t1")],
        reply: END,
      },
      {
        expect: "session/prompt",
        notify: [chunk("partial steer")],
        waitCancel: true,
        reply: { stopReason: "cancelled" },
      },
      promptReply("steered once"),
    ]);
    const h1 = [user("read a")];
    await run(h, opts(h1, { tools: [READ_TOOL] }));
    const live = h.deps.pool.get("ses-1")!;
    await waitForClaims(live);

    const h2 = [...h1, assistantCall("t1", { path: "a" }), toolResult("t1", "file A"), user("steer 1")];
    const { stream } = await h.model.doStream(opts(h2, { tools: [READ_TOOL] }));
    const reader = stream.getReader();
    await readUntilText(reader, "partial steer");
    await reader.cancel();

    const raced = await Promise.race([
      run(h, opts(h2, { tools: [READ_TOOL] })),
      new Promise<"hung">((resolve) => setTimeout(() => resolve("hung"), 1000)),
    ]);
    expect(raced).not.toBe("hung");
    if (raced === "hung") return;
    expect(errorsOf(raced)).toEqual([]);
    expect(finishOf(raced).finishReason.unified).toBe("stop");
    expect(h.starts()).toHaveLength(1);
    expect(h.recv("session/cancel")).toHaveLength(1);
    expect(textOf(raced)).toBe("steered once");
    expect(promptTexts(h)).toEqual([["read a"], ["steer 1"], ["steer 1"]]);
  });

  it("delivers deferred steering once after detaching during the follow-up turn", async () => {
    const waitForClaims = trackClaims();
    for (const extraSteer of [false, true]) {
      const h = harness([
        INIT,
        AUTH,
        NEW,
        {
          expect: "session/prompt",
          callMcp: readCall("t1", "a"),
          callMcps: [readCall("t2", "b")],
          notifyAfter: [chunk("both done")],
          reply: END,
        },
        {
          expect: "session/prompt",
          notify: [chunk("partial deferred")],
          waitCancel: true,
          reply: { stopReason: "cancelled" },
        },
        promptReply("deferred once"),
      ]);
      const h1 = [user("read a")];
      await run(h, opts(h1, { tools: [READ_TOOL] }));
      const live = h.deps.pool.get("ses-1")!;
      await waitForClaims(live);

      const h2 = [...h1, assistantCall("t1", { path: "a" }), toolResult("t1", "file A"), user("steer 1")];
      const second = await run(h, opts(h2, { tools: [READ_TOOL] }));
      expect(finishOf(second).finishReason.unified).toBe("tool-calls");
      await waitForClaims(live, 2);

      const h3 = [
        ...h2,
        assistantCall("t2", { path: "b" }),
        toolResult("t2", "file B"),
        ...(extraSteer ? [user("steer 2")] : []),
      ];
      const { stream } = await h.model.doStream(opts(h3, { tools: [READ_TOOL] }));
      const reader = stream.getReader();
      await readUntilText(reader, "partial deferred");
      await reader.cancel();

      const raced = await Promise.race([
        run(h, opts(h3, { tools: [READ_TOOL] })),
        new Promise<"hung">((resolve) => setTimeout(() => resolve("hung"), 1000)),
      ]);
      expect(raced).not.toBe("hung");
      if (raced === "hung") return;
      expect(errorsOf(raced)).toEqual([]);
      expect(finishOf(raced).finishReason.unified).toBe("stop");
      expect(h.starts()).toHaveLength(1);
      expect(h.recv("session/cancel")).toHaveLength(1);
      expect(textOf(raced)).toBe("deferred once");
      const expectedBlocks = extraSteer ? ["steer 1", "steer 2"] : ["steer 1"];
      expect(promptTexts(h)).toEqual([["read a"], expectedBlocks, expectedBlocks]);
    }
  });

  it("finishes the tool turn before sending deferred steering when the reader detaches", async () => {
    const waitForClaims = trackClaims();
    const h = harness([
      INIT,
      AUTH,
      NEW,
      {
        expect: "session/prompt",
        callMcp: readCall("t1", "a"),
        callMcps: [readCall("t2", "b")],
        notifyAfter: [chunk("tool text")],
        afterDelayMs: 60,
        reply: END,
      },
      promptReply("steer reply"),
    ]);
    const h1 = [user("read a")];
    await run(h, opts(h1, { tools: [READ_TOOL] }));
    const live = h.deps.pool.get("ses-1")!;
    await waitForClaims(live);

    const h2 = [...h1, assistantCall("t1", { path: "a" }), toolResult("t1", "file A"), user("steer 1")];
    await run(h, opts(h2, { tools: [READ_TOOL] }));
    await waitForClaims(live, 2);

    const h3 = [...h2, assistantCall("t2", { path: "b" }), toolResult("t2", "file B")];
    const { stream } = await h.model.doStream(opts(h3, { tools: [READ_TOOL] }));
    const reader = stream.getReader();
    await readUntilText(reader, "tool text");
    await reader.cancel();

    const fourth = await run(h, opts(h3, { tools: [READ_TOOL] }));
    expect(errorsOf(fourth)).toEqual([]);
    expect(finishOf(fourth).finishReason.unified).toBe("stop");
    expect(h.recv("session/cancel")).toHaveLength(0);
    expect(promptTexts(h)).toEqual([["read a"], ["steer 1"]]);
    expect(textOf(fourth)).toBe("steer reply");
  });

  it("does not resend steering or cancel after the follow-up turn pauses for tools", async () => {
    const waitForClaims = trackClaims();
    const h = harness([
      INIT,
      AUTH,
      NEW,
      {
        expect: "session/prompt",
        callMcp: readCall("t1", "a"),
        callMcps: [readCall("t2", "b")],
        notifyAfter: [chunk("both done")],
        reply: END,
      },
      {
        expect: "session/prompt",
        callMcp: readCall("t3", "c"),
        notifyAfter: [chunk("after t3")],
        afterDelayMs: 60,
        reply: END,
      },
    ]);
    const h1 = [user("read a")];
    await run(h, opts(h1, { tools: [READ_TOOL] }));
    const live = h.deps.pool.get("ses-1")!;
    await waitForClaims(live);

    const h2 = [...h1, assistantCall("t1", { path: "a" }), toolResult("t1", "file A"), user("steer 1")];
    await run(h, opts(h2, { tools: [READ_TOOL] }));
    await waitForClaims(live, 2);

    const h3 = [...h2, assistantCall("t2", { path: "b" }), toolResult("t2", "file B")];
    const third = await run(h, opts(h3, { tools: [READ_TOOL] }));
    expect(errorsOf(third)).toEqual([]);
    expect(finishOf(third).finishReason.unified).toBe("tool-calls");
    expect(live.takeDeferredBlocks()).toEqual([]);
    await waitForClaims(live, 3);

    const h4 = [...h3, assistantCall("t3", { path: "c" }), toolResult("t3", "file C")];
    const { stream } = await h.model.doStream(opts(h4, { tools: [READ_TOOL] }));
    const reader = stream.getReader();
    await readUntilText(reader, "after t3");
    await reader.cancel();

    const fifth = await run(h, opts(h4, { tools: [READ_TOOL] }));
    expect(errorsOf(fifth)).toEqual([]);
    expect(finishOf(fifth).finishReason.unified).toBe("stop");
    expect(h.recv("session/cancel")).toHaveLength(0);
    expect(promptTexts(h)).toEqual([["read a"], ["steer 1"]]);
  });

  it("preserves prior deferred blocks without duplicating unrecorded steering blocks on reader.cancel() mid-resumed-turn", async () => {
    const waitForClaims = trackClaims();
    const h = harness([
      INIT,
      AUTH,
      NEW,
      {
        expect: "session/prompt",
        callMcp: readCall("t1", "a"),
        callMcps: [readCall("t2a", "b1"), readCall("t2b", "b2")],
        notifyAfter: [chunk("all done")],
        reply: END,
      },
      promptReply("steered once"),
    ]);
    const h1 = [user("read a")];
    const first = await run(h, opts(h1, { tools: [READ_TOOL] }));
    expect(finishOf(first).finishReason.unified).toBe("tool-calls");
    const live = h.deps.pool.get("ses-1")!;
    await waitForClaims(live);

    const h2 = [...h1, assistantCall("t1", { path: "a" }), toolResult("t1", "file A"), user("steer 1")];
    const second = await run(h, opts(h2, { tools: [READ_TOOL] }));
    expect(errorsOf(second)).toEqual([]);
    expect(finishOf(second).finishReason.unified).toBe("tool-calls");
    await waitForClaims(live, 3);

    const twoCalls: LanguageModelV3Message = {
      role: "assistant",
      content: [
        { type: "tool-call", toolCallId: "t2a", toolName: "read", input: { path: "b1" } },
        { type: "tool-call", toolCallId: "t2b", toolName: "read", input: { path: "b2" } },
      ],
    };
    const h3Partial = [...h2, twoCalls, toolResult("t2a", "file B1"), user("steer 2")];
    const { stream } = await h.model.doStream(opts(h3Partial, { tools: [READ_TOOL] }));
    const reader = stream.getReader();
    await waitFor(() => bridgeTexts(h).includes("file B1"));
    await reader.cancel();

    const h4 = [...h2, twoCalls, toolResult("t2a", "file B1"), toolResult("t2b", "file B2"), user("steer 2")];
    const fourth = await run(h, opts(h4, { tools: [READ_TOOL] }));
    expect(errorsOf(fourth)).toEqual([]);
    expect(finishOf(fourth).finishReason.unified).toBe("stop");
    expect(h.recv("session/cancel")).toHaveLength(0);
    expect(bridgeTexts(h)).toEqual(["file A", "file B1", "file B2"]);
    expect(promptTexts(h)).toEqual([["read a"], ["steer 1", "steer 2"]]);
    expect(textOf(fourth)).toBe("all donesteered once");
  });

  it("does not leak unrecorded steering blocks into a pure interruption after reader.cancel() mid-resumed-turn", async () => {
    const waitForClaims = trackClaims();
    const h = harness([
      INIT,
      AUTH,
      NEW,
      {
        expect: "session/prompt",
        callMcps: [readCall("t1a", "a"), readCall("t1b", "b")],
        reply: { stopReason: "cancelled" },
      },
      promptReply("interrupted ok"),
    ]);
    const h1 = [user("read both")];
    const first = await run(h, opts(h1, { tools: [READ_TOOL] }));
    expect(finishOf(first).finishReason.unified).toBe("tool-calls");
    const live = h.deps.pool.get("ses-1")!;
    await waitForClaims(live, 2);

    const twoCalls: LanguageModelV3Message = {
      role: "assistant",
      content: [
        { type: "tool-call", toolCallId: "t1a", toolName: "read", input: { path: "a" } },
        { type: "tool-call", toolCallId: "t1b", toolName: "read", input: { path: "b" } },
      ],
    };
    const h2 = [...h1, twoCalls, toolResult("t1a", "file A"), user("stale steer")];
    const { stream } = await h.model.doStream(opts(h2, { tools: [READ_TOOL] }));
    const reader = stream.getReader();
    await waitFor(() => bridgeTexts(h).includes("file A"));
    await reader.cancel();

    const h3 = [...h1, twoCalls, user("never mind")];
    const third = await run(h, opts(h3, { tools: [READ_TOOL] }));
    expect(errorsOf(third)).toEqual([]);
    expect(finishOf(third).finishReason.unified).toBe("stop");
    expect(h.starts()).toHaveLength(1);
    expect(h.recv("session/cancel")).toHaveLength(1);
    expect(bridgeTexts(h)).toEqual(["file A", CANCELLED_TEXT]);
    expect(promptTexts(h)).toEqual([["read both"], ["never mind"]]);
    expect(textOf(third)).toBe("interrupted ok");
  });
});
