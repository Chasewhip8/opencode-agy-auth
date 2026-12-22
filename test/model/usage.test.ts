import { Effect } from "effect";
import { describe, expect, it, vi } from "vitest";
import { AgyLanguageModel } from "../../packages/opencode/model/language-model";
import {
  AUTH,
  assistant,
  assistantCall,
  at,
  CLOSE,
  chunk,
  END,
  errorsOf,
  finishOf,
  type Harness,
  harness,
  INIT,
  MODELS,
  NEW,
  opts,
  PROMPT_OK,
  READ_TOOL,
  readCall,
  run,
  runModel,
  system,
  toolResult,
  user,
} from "./harness";

function usageUpdate(
  used: number,
  {
    sessionId = "s1",
    size = 1_048_576,
    turnUsage,
  }: {
    sessionId?: string;
    size?: number;
    turnUsage?: Record<string, unknown>;
  } = {},
) {
  return {
    method: "session/update",
    params: {
      sessionId,
      update: {
        sessionUpdate: "usage_update",
        used,
        size,
        ...(turnUsage ? { _meta: { antigravity: { turnUsage } } } : {}),
      },
    },
  };
}

const turnUsageUpdate = (used: number, turnUsage: Record<string, unknown>) => usageUpdate(used, { turnUsage });

async function readBothFiles(h: Harness) {
  const request = [user("read a and b")];
  const afterA = [...request, assistantCall("t1", { path: "a" }), toolResult("t1", "A")];
  const afterB = [...afterA, assistantCall("t2", { path: "b" }), toolResult("t2", "B")];
  return [
    finishOf(await run(h, opts(request, { tools: [READ_TOOL] }))),
    finishOf(await run(h, opts(afterA, { tools: [READ_TOOL] }))),
    finishOf(await run(h, opts(afterB, { tools: [READ_TOOL] }))),
  ] as const;
}

describe("AgyLanguageModel token usage", () => {
  it("reports agy context use on tool-call steps from usage_update", async () => {
    const h = harness([
      INIT,
      AUTH,
      NEW,
      {
        expect: "session/prompt",
        notify: [usageUpdate(4321)],
        callMcp: readCall("t1", "a"),
        reply: END,
      },
    ]);
    const parts = await run(h, opts([user("read a")], { tools: [READ_TOOL] }));
    const f = finishOf(parts);
    expect(f.finishReason.unified).toBe("tool-calls");
    expect(f.usage.inputTokens.total).toBe(4321);
    expect(f.usage.inputTokens.noCache).toBe(4321);
    expect(f.usage.inputTokens.cacheRead).toBeUndefined();
    expect(f.usage.outputTokens.total).toBeUndefined();
  });

  it("reconciles multi-step tool-call usage against cumulative PromptResult.usage", async () => {
    const h = harness([
      INIT,
      AUTH,
      NEW,
      {
        expect: "session/prompt",
        notify: [usageUpdate(5000)],
        callMcp: readCall("t1", "a"),
        rounds: [
          { notify: [usageUpdate(6200)], callMcp: readCall("t2", "b") },
          { notify: [usageUpdate(7000), chunk("done")] },
        ],
        reply: {
          stopReason: "end_turn",
          usage: {
            inputTokens: 7000,
            cachedReadTokens: 11200,
            cachedWriteTokens: 0,
            outputTokens: 300,
            thoughtTokens: 100,
            totalTokens: 18500,
          },
        },
      },
    ]);
    const [s1, s2, s3] = await readBothFiles(h);
    expect(s1.finishReason.unified).toBe("tool-calls");
    expect(s1.usage.inputTokens).toEqual({ total: 5000, noCache: 5000, cacheRead: undefined, cacheWrite: undefined });

    expect(s2.finishReason.unified).toBe("tool-calls");
    expect(s2.usage.inputTokens).toEqual({ total: 6200, noCache: 1200, cacheRead: 5000, cacheWrite: undefined });

    expect(s3.finishReason.unified).toBe("stop");
    expect(s3.usage.inputTokens).toEqual({ total: 7000, noCache: 800, cacheRead: 6200, cacheWrite: 0 });
    expect(s3.usage.outputTokens).toEqual({ total: 300, text: 200, reasoning: 100 });
  });

  it("emits empty usage for subsequent tool calls in the same parallel batch without a new usage_update", async () => {
    const h = harness([
      INIT,
      AUTH,
      NEW,
      {
        expect: "session/prompt",
        notify: [usageUpdate(5000)],
        callMcp: readCall("t1", "a"),
        rounds: [{ callMcp: readCall("t2", "b") }, { notify: [usageUpdate(6000), chunk("done")] }],
        reply: {
          stopReason: "end_turn",
          usage: { inputTokens: 6000, cachedReadTokens: 5000, outputTokens: 100, totalTokens: 11100 },
        },
      },
    ]);
    const [s1, s2, s3] = await readBothFiles(h);
    expect(s1.usage.inputTokens).toEqual({ total: 5000, noCache: 5000, cacheRead: undefined, cacheWrite: undefined });

    expect(s2.finishReason.unified).toBe("tool-calls");
    expect(s2.usage.inputTokens).toEqual({
      total: undefined,
      noCache: undefined,
      cacheRead: undefined,
      cacheWrite: undefined,
    });

    expect(s3.finishReason.unified).toBe("stop");
    expect(s3.usage.inputTokens).toEqual({ total: 6000, noCache: 1000, cacheRead: 5000, cacheWrite: undefined });
  });

  it("carries warm context across turns within cache TTL and resets to cold after TTL expires", async () => {
    let clock = 1_000_000;
    const h = harness(
      [
        INIT,
        AUTH,
        NEW,
        {
          expect: "session/prompt",
          notify: [usageUpdate(4000), chunk("hi")],
          reply: { stopReason: "end_turn", usage: { inputTokens: 4000, cachedReadTokens: 0, outputTokens: 50 } },
        },
        {
          expect: "session/prompt",
          notify: [usageUpdate(4800)],
          callMcp: readCall("t1", "a"),
          rounds: [{ notify: [usageUpdate(5200), chunk("ok")] }],
          reply: { stopReason: "end_turn", usage: { inputTokens: 1200, cachedReadTokens: 8800, outputTokens: 60 } },
        },
        {
          expect: "session/prompt",
          notify: [usageUpdate(6000)],
          callMcp: readCall("t2", "b"),
          rounds: [{ notify: [usageUpdate(6500), chunk("fresh")] }],
          reply: { stopReason: "end_turn", usage: { inputTokens: 6500, cachedReadTokens: 6000, outputTokens: 40 } },
        },
      ],
      { deps: { now: () => clock } },
    );

    const turn1 = [user("hello")];
    const f1 = finishOf(await run(h, opts(turn1, { tools: [READ_TOOL] })));
    expect(f1.usage.inputTokens).toEqual({ total: 4000, noCache: 4000, cacheRead: 0, cacheWrite: undefined });

    clock += 60_000;
    const turn2a = [...turn1, assistant("hi"), user("next")];
    const f2a = finishOf(await run(h, opts(turn2a, { tools: [READ_TOOL] })));
    expect(f2a.usage.inputTokens).toEqual({ total: 4800, noCache: 800, cacheRead: 4000, cacheWrite: undefined });

    const turn2b = [...turn2a, assistantCall("t1", { path: "a" }), toolResult("t1", "A")];
    const f2b = finishOf(await run(h, opts(turn2b, { tools: [READ_TOOL] })));
    expect(f2b.usage.inputTokens).toEqual({ total: 5200, noCache: 400, cacheRead: 4800, cacheWrite: undefined });

    clock += 300_001;
    const turn3a = [...turn2b, assistant("ok"), user("later")];
    const f3a = finishOf(await run(h, opts(turn3a, { tools: [READ_TOOL] })));
    expect(f3a.usage.inputTokens).toEqual({ total: 6000, noCache: 6000, cacheRead: undefined, cacheWrite: undefined });

    const turn3b = [...turn3a, assistantCall("t2", { path: "b" }), toolResult("t2", "B")];
    const f3b = finishOf(await run(h, opts(turn3b, { tools: [READ_TOOL] })));
    expect(f3b.usage.inputTokens).toEqual({ total: 6500, noCache: 500, cacheRead: 6000, cacheWrite: undefined });
  });

  it("clamps final residual usage to zero when intermediate step attribution overshoots PromptResult.usage", async () => {
    let clock = 1_000_000;
    const h = harness(
      [
        INIT,
        AUTH,
        NEW,
        {
          expect: "session/prompt",
          notify: [usageUpdate(5000), chunk("hi")],
          reply: { stopReason: "end_turn", usage: { inputTokens: 5000, cachedReadTokens: 0, outputTokens: 20 } },
        },
        {
          expect: "session/prompt",
          notify: [usageUpdate(5500)],
          callMcp: readCall("t1", "a"),
          rounds: [{ notify: [usageUpdate(5600), chunk("done")] }],
          reply: { stopReason: "end_turn", usage: { inputTokens: 400, cachedReadTokens: 1000, outputTokens: 50 } },
        },
      ],
      { deps: { now: () => clock } },
    );

    const turn1 = [user("hello")];
    await run(h, opts(turn1, { tools: [READ_TOOL] }));
    clock += 10_000;
    const turn2a = [...turn1, assistant("hi"), user("next")];
    const f2a = finishOf(await run(h, opts(turn2a, { tools: [READ_TOOL] })));
    expect(f2a.usage.inputTokens).toEqual({ total: 5500, noCache: 500, cacheRead: 5000, cacheWrite: undefined });

    const turn2b = [...turn2a, assistantCall("t1", { path: "a" }), toolResult("t1", "A")];
    const f2b = finishOf(await run(h, opts(turn2b, { tools: [READ_TOOL] })));
    expect(f2b.usage.inputTokens).toEqual({ total: 0, noCache: 0, cacheRead: 0, cacheWrite: undefined });
    expect(f2b.usage.outputTokens.total).toBe(50);
  });

  it("resets cached context prior when session resets after history rewrite", async () => {
    let clock = 1_000_000;
    const h = harness(
      [
        INIT,
        AUTH,
        NEW,
        {
          expect: "session/prompt",
          notify: [usageUpdate(5000), chunk("hi")],
          reply: { stopReason: "end_turn", usage: { inputTokens: 5000, cachedReadTokens: 0, outputTokens: 20 } },
        },
        CLOSE,
        {
          expect: "session/new",
          reply: { sessionId: "s2", models: { availableModels: MODELS, currentModelId: "m1" } },
        },
        {
          expect: "session/prompt",
          notify: [usageUpdate(6000, { sessionId: "s2" })],
          callMcp: readCall("t1", "a"),
          rounds: [{ notify: [usageUpdate(6500, { sessionId: "s2" }), chunk("fresh")] }],
          reply: { stopReason: "end_turn", usage: { inputTokens: 6500, cachedReadTokens: 6000, outputTokens: 30 } },
        },
      ],
      { deps: { now: () => clock } },
    );

    const turn1 = [system("sys-1"), user("hello")];
    await run(h, opts(turn1, { tools: [READ_TOOL] }));
    clock += 10_000;
    const turn2 = [system("sys-1"), user("compacted summary")];
    const f2 = finishOf(await run(h, opts(turn2, { tools: [READ_TOOL] })));
    expect(f2.usage.inputTokens).toEqual({ total: 6000, noCache: 6000, cacheRead: undefined, cacheWrite: undefined });
  });

  it("uses usage_update._meta.antigravity.turnUsage deltas across tool-call steps and reconciles exact totals", async () => {
    const round1 = {
      inputTokens: 5852,
      cachedReadTokens: 0,
      cachedWriteTokens: 100,
      outputTokens: 136,
      thoughtTokens: 93,
      totalTokens: 6088,
    };
    const round2 = {
      inputTokens: 8259,
      cachedReadTokens: 3607,
      cachedWriteTokens: 150,
      outputTokens: 194,
      thoughtTokens: 109,
      totalTokens: 12210,
    };
    const round3 = {
      inputTokens: 10392,
      cachedReadTokens: 7572,
      cachedWriteTokens: 150,
      outputTokens: 204,
      thoughtTokens: 117,
      totalTokens: 18318,
    };
    const h = harness([
      INIT,
      AUTH,
      NEW,
      {
        expect: "session/prompt",
        notify: [usageUpdate(0), turnUsageUpdate(5988, round1)],
        callMcp: readCall("t1", "a"),
        rounds: [
          { notify: [turnUsageUpdate(6072, round2)], callMcp: readCall("t2", "b") },
          { notify: [turnUsageUpdate(6108, round3), chunk("done")] },
        ],
        reply: { stopReason: "end_turn", usage: round3 },
      },
    ]);
    const [s1, s2, s3] = await readBothFiles(h);
    expect(s1.finishReason.unified).toBe("tool-calls");
    expect(s1.usage.inputTokens).toEqual({ total: 5952, noCache: 5852, cacheRead: 0, cacheWrite: 100 });
    expect(s1.usage.outputTokens).toEqual({ total: 136, text: 43, reasoning: 93 });

    expect(s2.finishReason.unified).toBe("tool-calls");
    expect(s2.usage.inputTokens).toEqual({ total: 6064, noCache: 2407, cacheRead: 3607, cacheWrite: 50 });
    expect(s2.usage.outputTokens).toEqual({ total: 58, text: 42, reasoning: 16 });

    expect(s3.finishReason.unified).toBe("stop");
    expect(s3.usage.inputTokens).toEqual({ total: 6098, noCache: 2133, cacheRead: 3965, cacheWrite: 0 });
    expect(s3.usage.outputTokens).toEqual({ total: 10, text: 2, reasoning: 8 });
  });

  it("emits empty usage for subsequent parallel tool calls after consuming turnUsage", async () => {
    const round1 = { inputTokens: 4000, cachedReadTokens: 1000, outputTokens: 80, thoughtTokens: 30 };
    const round2 = { inputTokens: 5200, cachedReadTokens: 5000, outputTokens: 110, thoughtTokens: 40 };
    const h = harness([
      INIT,
      AUTH,
      NEW,
      {
        expect: "session/prompt",
        notify: [turnUsageUpdate(5080, round1)],
        callMcp: readCall("t1", "a"),
        rounds: [{ callMcp: readCall("t2", "b") }, { notify: [turnUsageUpdate(5230, round2), chunk("done")] }],
        reply: { stopReason: "end_turn", usage: round2 },
      },
    ]);
    const [s1, s2, s3] = await readBothFiles(h);
    expect(s1.usage.inputTokens).toEqual({ total: 5000, noCache: 4000, cacheRead: 1000, cacheWrite: undefined });
    expect(s1.usage.outputTokens).toEqual({ total: 80, text: 50, reasoning: 30 });

    expect(s2.finishReason.unified).toBe("tool-calls");
    expect(s2.usage.inputTokens).toEqual({
      total: undefined,
      noCache: undefined,
      cacheRead: undefined,
      cacheWrite: undefined,
    });
    expect(s2.usage.outputTokens).toEqual({ total: undefined, text: undefined, reasoning: undefined });

    expect(s3.finishReason.unified).toBe("stop");
    expect(s3.usage.inputTokens).toEqual({ total: 5200, noCache: 1200, cacheRead: 4000, cacheWrite: undefined });
    expect(s3.usage.outputTokens).toEqual({ total: 30, text: 20, reasoning: 10 });
  });

  it("coalesces multiple turnUsage updates before a pause and resets counters on the next turn", async () => {
    const h = harness([
      INIT,
      AUTH,
      NEW,
      {
        expect: "session/prompt",
        notify: [
          turnUsageUpdate(3000, { inputTokens: 2900, cachedReadTokens: 0, outputTokens: 100, thoughtTokens: 40 }),
          turnUsageUpdate(3500, { inputTokens: 3400, cachedReadTokens: 2800, outputTokens: 150, thoughtTokens: 60 }),
        ],
        callMcp: readCall("t1", "a"),
        rounds: [
          {
            notify: [
              turnUsageUpdate(3600, {
                inputTokens: 3800,
                cachedReadTokens: 6000,
                outputTokens: 180,
                thoughtTokens: 70,
              }),
              chunk("first"),
            ],
          },
        ],
        reply: {
          stopReason: "end_turn",
          usage: { inputTokens: 3800, cachedReadTokens: 6000, outputTokens: 180, thoughtTokens: 70 },
        },
      },
      {
        expect: "session/prompt",
        notify: [
          turnUsageUpdate(4000, { inputTokens: 800, cachedReadTokens: 3150, outputTokens: 50, thoughtTokens: 10 }),
        ],
        callMcp: readCall("t2", "b"),
        rounds: [
          {
            notify: [
              turnUsageUpdate(4100, { inputTokens: 1100, cachedReadTokens: 6950, outputTokens: 75, thoughtTokens: 15 }),
              chunk("second"),
            ],
          },
        ],
        reply: {
          stopReason: "end_turn",
          usage: { inputTokens: 1100, cachedReadTokens: 6950, outputTokens: 75, thoughtTokens: 15 },
        },
      },
    ]);

    const t1a = [user("read a")];
    const f1a = finishOf(await run(h, opts(t1a, { tools: [READ_TOOL] })));
    expect(f1a.usage.inputTokens).toEqual({ total: 6200, noCache: 3400, cacheRead: 2800, cacheWrite: undefined });
    expect(f1a.usage.outputTokens).toEqual({ total: 150, text: 90, reasoning: 60 });

    const t1b = [...t1a, assistantCall("t1", { path: "a" }), toolResult("t1", "A")];
    const f1b = finishOf(await run(h, opts(t1b, { tools: [READ_TOOL] })));
    expect(f1b.usage.inputTokens).toEqual({ total: 3600, noCache: 400, cacheRead: 3200, cacheWrite: undefined });
    expect(f1b.usage.outputTokens).toEqual({ total: 30, text: 20, reasoning: 10 });

    const t2a = [...t1b, assistant("first"), user("read b")];
    const f2a = finishOf(await run(h, opts(t2a, { tools: [READ_TOOL] })));
    expect(f2a.usage.inputTokens).toEqual({ total: 3950, noCache: 800, cacheRead: 3150, cacheWrite: undefined });
    expect(f2a.usage.outputTokens).toEqual({ total: 50, text: 40, reasoning: 10 });

    const t2b = [...t2a, assistantCall("t2", { path: "b" }), toolResult("t2", "B")];
    const f2b = finishOf(await run(h, opts(t2b, { tools: [READ_TOOL] })));
    expect(f2b.usage.inputTokens).toEqual({ total: 4100, noCache: 300, cacheRead: 3800, cacheWrite: undefined });
    expect(f2b.usage.outputTokens).toEqual({ total: 25, text: 20, reasoning: 5 });
  });

  it("ignores invalid turnUsage metadata and clamps regressive deltas to zero", async () => {
    const h = harness([
      INIT,
      AUTH,
      NEW,
      {
        expect: "session/prompt",
        notify: [turnUsageUpdate(4321, { inputTokens: "bad", outputTokens: -5 })],
        callMcp: readCall("t1", "a"),
        rounds: [
          {
            notify: [
              turnUsageUpdate(5000, {
                inputTokens: 1000,
                cachedReadTokens: 0,
                cachedWriteTokens: 20,
                outputTokens: 60,
                thoughtTokens: 25,
              }),
            ],
            callMcp: readCall("t2", "b"),
          },
          { notify: [chunk("done")] },
        ],
        reply: {
          stopReason: "end_turn",
          usage: {
            inputTokens: 500,
            cachedReadTokens: 0,
            cachedWriteTokens: 10,
            outputTokens: 40,
            thoughtTokens: 10,
          },
        },
      },
    ]);
    const [s1, s2, s3] = await readBothFiles(h);
    expect(s1.usage.inputTokens).toEqual({ total: 4321, noCache: 4321, cacheRead: undefined, cacheWrite: undefined });
    expect(s1.usage.outputTokens.total).toBeUndefined();

    expect(s2.usage.inputTokens).toEqual({ total: 20, noCache: 0, cacheRead: 0, cacheWrite: 20 });
    expect(s2.usage.outputTokens).toEqual({ total: 60, text: 35, reasoning: 25 });

    expect(s3.usage.inputTokens).toEqual({ total: 0, noCache: 0, cacheRead: 0, cacheWrite: 0 });
    expect(s3.usage.outputTokens).toEqual({ total: 0, text: 0, reasoning: 0 });
  });
});

describe("AgyLanguageModel context limits", () => {
  it("routes context updates to the initiating account across a warm handover with a parked turn", async () => {
    const original = { method: "oauth-personal", identity: "account", epoch: 1 } as const;
    const current = { ...original, epoch: 2 };
    const onModels = vi.fn();
    const onAuthStatus = vi.fn();
    const before = vi.fn();
    const after = vi.fn();
    const usage = (size: number) => usageUpdate(10, { size });
    const h = harness(
      [
        INIT,
        AUTH,
        NEW,
        {
          expect: "session/prompt",
          callMcp: readCall("t1", "a"),
          notifyAfter: [usage(10_000), chunk("done")],
          reply: END,
        },
        { expect: "session/set_model", notify: [usage(20_000)], reply: {} },
        { expect: "session/prompt", notify: [usage(30_000), chunk("ok")], reply: END },
      ],
      { deps: { auth: () => Effect.succeed(original), onModels, onAuthStatus, onContextLimit: before } },
    );
    const settings = { tools: [READ_TOOL] };
    const history = [user("read a")];
    const first = await h.model.doGenerate(opts(history, settings));
    expect(first.finishReason.unified).toBe("tool-calls");
    expect(onModels).toHaveBeenCalledWith(MODELS, original);
    expect(onAuthStatus).toHaveBeenCalledWith(undefined, original);
    expect(before).not.toHaveBeenCalled();

    const next = new AgyLanguageModel("claude-sonnet-4-6", {
      ...h.deps,
      auth: () => Effect.succeed(current),
      onContextLimit: after,
    });
    await next.doGenerate(
      opts([...history, assistantCall("t1", { path: "a" }), toolResult("t1", "file A"), user("follow up")], settings),
    );
    expect(h.starts()).toHaveLength(1);
    expect(before.mock.calls).toEqual([["m1", 10_000, original]]);
    expect(after.mock.calls).toEqual([
      ["claude-sonnet-4-6", 20_000, current],
      ["claude-sonnet-4-6", 30_000, current],
    ]);
  });

  it("invokes onContextLimit from usage_update during session/prompt and ignores invalid sizes", async () => {
    const onContextLimit = vi.fn();
    const h = harness(
      [
        INIT,
        AUTH,
        NEW,
        {
          expect: "session/prompt",
          notify: [usageUpdate(100, { size: 0 }), usageUpdate(120, { size: -5 }), usageUpdate(4321), chunk("ok")],
          reply: END,
        },
      ],
      { deps: { onContextLimit } },
    );

    const parts = await run(h, opts([user("hi")]));
    expect(errorsOf(parts)).toEqual([]);
    expect(onContextLimit).toHaveBeenCalledTimes(1);
    expect(onContextLimit).toHaveBeenCalledWith("m1", 1_048_576, { method: "oauth-personal", identity: "none" });
  });

  it("invokes onContextLimit with the new modelId when usage_update arrives during session/set_model", async () => {
    const onContextLimit = vi.fn();
    const h = harness(
      [
        INIT,
        AUTH,
        NEW,
        PROMPT_OK,
        {
          expect: "session/set_model",
          notify: [usageUpdate(500, { size: 1_000_000 })],
          reply: {},
        },
        PROMPT_OK,
      ],
      { deps: { onContextLimit } },
    );

    const first = await run(h, opts([user("first")]));
    expect(errorsOf(first)).toEqual([]);
    expect(onContextLimit).not.toHaveBeenCalled();

    const switchedModel = new AgyLanguageModel("claude-sonnet-4-6", h.deps);
    const second = await runModel(switchedModel, opts([user("first"), assistant("ok"), user("second")]));
    expect(errorsOf(second)).toEqual([]);
    expect(onContextLimit).toHaveBeenCalledTimes(1);
    expect(onContextLimit).toHaveBeenCalledWith("claude-sonnet-4-6", 1_000_000, {
      method: "oauth-personal",
      identity: "none",
    });
  });

  it("does not invoke onContextLimit when session/set_model rejects after emitting usage_update", async () => {
    const onContextLimit = vi.fn();
    const h = harness(
      [
        INIT,
        AUTH,
        NEW,
        PROMPT_OK,
        {
          expect: "session/set_model",
          notify: [usageUpdate(500, { size: 1_000_000 })],
          error: { code: -32603, message: "unsupported model" },
        },
        {
          expect: "session/prompt",
          notify: [usageUpdate(600), chunk("still m1")],
          reply: END,
        },
      ],
      { deps: { onContextLimit } },
    );

    const first = await run(h, opts([user("first")]));
    expect(errorsOf(first)).toEqual([]);

    const switchedModel = new AgyLanguageModel("claude-sonnet-4-6", h.deps);
    const second = await runModel(switchedModel, opts([user("first"), assistant("ok"), user("second")]));
    expect(errorsOf(second)).toHaveLength(1);
    expect(at(errorsOf(second)).error.message).toContain("unsupported model");
    expect(onContextLimit).not.toHaveBeenCalled();
    expect(h.deps.pool.get("ses-1")?.currentModelId).toBe("m1");
    expect(h.deps.pool.get("ses-1")?.config.session.modelId).toBe("m1");

    const third = await run(h, opts([user("first"), assistant("ok"), user("third")]));
    expect(errorsOf(third)).toEqual([]);
    expect(onContextLimit).toHaveBeenCalledTimes(1);
    expect(onContextLimit).toHaveBeenCalledWith("m1", 1_048_576, { method: "oauth-personal", identity: "none" });
  });
});
