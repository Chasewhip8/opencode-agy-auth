import { type LanguageModelV3Message } from "@ai-sdk/provider";
import { Effect } from "effect";
import { describe, expect, it, vi } from "vitest";
import { FORK_HEADER, STILL_RUNNING_TEXT } from "../../packages/opencode/constants";
import { AgyLanguageModel } from "../../packages/opencode/model/language-model";
import { catalogModels } from "../../packages/opencode/provider/variants";
import {
  AUTH,
  assistant,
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
  MODELS,
  NEW,
  opts,
  PROMPT_OK,
  paramsOf,
  promptReply,
  promptTexts,
  READ_TOOL,
  type Received,
  readCall,
  run,
  runModel,
  savedRecord,
  system,
  textOf,
  toolResult,
  trackClaims,
  trackUnhandledRejections,
  user,
  waitFor,
} from "./harness";

describe("AgyLanguageModel model selection", () => {
  it("selects the model and ignores a tier option", async () => {
    const onModels = vi.fn();
    const h = harness([INIT, AUTH, NEW, { expect: "session/set_model", reply: {} }, PROMPT_OK], {
      modelId: "claude-sonnet-4-6",
      deps: { onModels },
    });
    await run(h, opts([user("hi")], { providerOptions: { "google-agy-acp": { tier: "low" } } }));
    expect(paramsOf(h, "session/set_model")).toEqual({ sessionId: "s1", modelId: "claude-sonnet-4-6" });
    expect(h.recv("session/set_config_option")).toHaveLength(0);
    expect(onModels).toHaveBeenCalledWith(MODELS, { method: "oauth-personal", identity: "none" });
  });

  it("switches models in place via session/set_model without restarting process or replaying history", async () => {
    const h = harness([INIT, AUTH, NEW, PROMPT_OK, { expect: "session/set_model", reply: {} }, PROMPT_OK]);
    const first = await run(h, opts([user("first")]));
    expect(errorsOf(first)).toEqual([]);

    const switchedModel = new AgyLanguageModel("claude-sonnet-4-6", h.deps);
    const second = await runModel(switchedModel, opts([user("first"), assistant("ok"), user("second")]));
    expect(errorsOf(second)).toEqual([]);
    expect(finishOf(second).finishReason.unified).toBe("stop");
    expect(h.starts()).toHaveLength(1);
    expect(h.recv("session/close")).toHaveLength(0);
    expect(h.recv("session/new")).toHaveLength(1);
    expect(h.recv("session/set_model")).toHaveLength(1);
    expect(paramsOf(h, "session/set_model")).toEqual({
      sessionId: "s1",
      modelId: "claude-sonnet-4-6",
    });
    expect(promptTexts(h)).toEqual([["first"], ["second"]]);
  });

  it("does not emit redundant session/set_model on subsequent prompts with the same model", async () => {
    const h = harness([INIT, AUTH, NEW, PROMPT_OK, { expect: "session/set_model", reply: {} }, PROMPT_OK, PROMPT_OK]);
    await run(h, opts([user("first")]));

    const switchedModel = new AgyLanguageModel("claude-sonnet-4-6", h.deps);
    const h1 = [user("first"), assistant("ok"), user("second")];
    await runModel(switchedModel, opts(h1));

    const h2 = [...h1, assistant("ok"), user("third")];
    const third = await runModel(switchedModel, opts(h2));
    expect(errorsOf(third)).toEqual([]);
    expect(finishOf(third).finishReason.unified).toBe("stop");
    expect(h.starts()).toHaveLength(1);
    expect(h.recv("session/set_model")).toHaveLength(1);
    expect(promptTexts(h)).toEqual([["first"], ["second"], ["third"]]);
  });

  it("resumes stored agy session and switches model after an idle process exit without checkpoint replay", async () => {
    const h = harness({
      runs: [
        [INIT, AUTH, NEW, PROMPT_OK],
        [
          INIT,
          AUTH,
          { expect: "session/resume", reply: { models: NEW.reply.models } },
          { expect: "session/set_model", reply: {} },
          PROMPT_OK,
        ],
      ],
    });
    const history = [user("hi")];
    await run(h, opts(history));
    const live = h.deps.pool.get("ses-1")!;
    await live.proc.dispose();

    const switchedModel = new AgyLanguageModel("claude-sonnet-4-6", h.deps);
    const second = await runModel(switchedModel, opts([...history, assistant("ok"), user("again")]));
    expect(errorsOf(second)).toEqual([]);
    expect(finishOf(second).finishReason.unified).toBe("stop");
    expect(h.starts()).toHaveLength(2);
    expect(h.recv("session/new")).toHaveLength(1);
    expect(h.recv("session/resume")).toHaveLength(1);
    expect(paramsOf(h, "session/resume").sessionId).toBe("s1");
    expect(h.recv("session/set_model")).toHaveLength(1);
    expect(paramsOf(h, "session/set_model")).toEqual({
      sessionId: "s1",
      modelId: "claude-sonnet-4-6",
    });
    expect(promptTexts(h)).toEqual([["hi"], ["again"]]);
  });

  it("opens a new session directly on the new model when editing history while switching model", async () => {
    const h = harness([
      INIT,
      AUTH,
      NEW,
      PROMPT_OK,
      CLOSE,
      {
        expect: "session/new",
        reply: {
          sessionId: "s2",
          models: NEW.reply.models,
          modes: { currentModeId: "auto" },
        },
      },
      { expect: "session/set_model", reply: {} },
      { expect: "session/set_config_option", reply: {} },
      promptReply("ok", "s2"),
    ]);
    await run(h, opts([user("first")]));

    const switchedModel = new AgyLanguageModel("claude-sonnet-4-6", h.deps);
    const second = await runModel(switchedModel, opts([user("edited"), assistant("x"), user("next")]));
    expect(errorsOf(second)).toEqual([]);
    expect(finishOf(second).finishReason.unified).toBe("stop");
    expect(h.starts()).toHaveLength(1);
    expect(paramsOf(h, "session/close")).toEqual({ sessionId: "s1" });
    expect(h.recv("session/new")).toHaveLength(2);
    expect(h.recv("session/set_model")).toHaveLength(1);
    expect(paramsOf(h, "session/set_model")).toEqual({
      sessionId: "s2",
      modelId: "claude-sonnet-4-6",
    });
    const postNewMethods = h
      .entries()
      .filter((e): e is Received => e.kind === "recv" && e.message.params?.sessionId === "s2")
      .map((e) => e.message.method);
    expect(postNewMethods).toEqual(["session/set_model", "session/set_config_option", "session/prompt"]);
    expect((await savedRecord(h)).agySessionId).toBe("s2");
  });

  it("switches model before a follow-up turn after a resumed turn settles", async () => {
    const h = harness(
      [
        INIT,
        AUTH,
        NEW,
        { expect: "session/prompt", callMcp: readCall("t1", "a"), reply: END },
        { expect: "session/set_model", reply: {} },
        promptReply("thanks"),
      ],
      { deps: { softTimeoutMs: 20 } },
    );
    const history = [user("read a")];
    const first = await run(h, opts(history, { tools: [READ_TOOL] }));
    expect(finishOf(first).finishReason.unified).toBe("tool-calls");
    await waitFor(() => bridgeTexts(h)[0] === STILL_RUNNING_TEXT);

    const switchedModel = new AgyLanguageModel("claude-sonnet-4-6", h.deps);
    const second = await runModel(
      switchedModel,
      opts([...history, assistantCall("t1", { path: "a" }), toolResult("t1", "late A")], { tools: [READ_TOOL] }),
    );
    expect(errorsOf(second)).toEqual([]);
    expect(finishOf(second).finishReason.unified).toBe("stop");
    expect(h.starts()).toHaveLength(1);
    const sessionMethods = h
      .entries()
      .filter(
        (e): e is Received =>
          e.kind === "recv" && (e.message.method === "session/prompt" || e.message.method === "session/set_model"),
      )
      .map((e) => e.message.method);
    expect(sessionMethods).toEqual(["session/prompt", "session/set_model", "session/prompt"]);
    expect(paramsOf(h, "session/set_model")).toEqual({
      sessionId: "s1",
      modelId: "claude-sonnet-4-6",
    });
    expect(promptTexts(h)[1]![0]).toBe('<tool-result id="t1">\nlate A\n</tool-result>');
  });
});

describe("AgyLanguageModel switching models during steering", () => {
  it("composes model switching with [tool, user] steering before the follow-up turn", async () => {
    const waitForClaims = trackClaims();
    const h = harness([
      INIT,
      AUTH,
      NEW,
      {
        expect: "session/prompt",
        callMcp: readCall("t1", "a"),
        notifyAfter: [chunk("read done")],
        reply: END,
      },
      { expect: "session/set_model", reply: {} },
      promptReply("steered on new model"),
    ]);
    const history = [user("read a")];
    await run(h, opts(history, { tools: [READ_TOOL] }));
    await waitForClaims(h.deps.pool.get("ses-1")!);

    const switchedModel = new AgyLanguageModel("claude-sonnet-4-6", h.deps);
    const second = await runModel(
      switchedModel,
      opts([...history, assistantCall("t1", { path: "a" }), toolResult("t1", "file A"), user("switch and steer")], {
        tools: [READ_TOOL],
      }),
    );
    expect(errorsOf(second)).toEqual([]);
    expect(finishOf(second).finishReason.unified).toBe("stop");
    expect(h.recv("session/cancel")).toHaveLength(0);
    expect(bridgeTexts(h)).toEqual(["file A"]);
    const methods = h
      .entries()
      .filter(
        (e): e is Received =>
          e.kind === "recv" && (e.message.method === "session/prompt" || e.message.method === "session/set_model"),
      )
      .map((e) => e.message.method);
    expect(methods).toEqual(["session/prompt", "session/set_model", "session/prompt"]);
    expect(promptTexts(h)).toEqual([["read a"], ["switch and steer"]]);
  });

  it("preserves deferred steering and late tool results when session/set_model rejects mid-step", async () => {
    const waitForClaims = trackClaims();
    const h = harness(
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
        { expect: "session/set_model", error: { code: -32603, message: "unsupported model" } },
        promptReply("delivered"),
      ],
      { deps: { softTimeoutMs: 40 } },
    );
    const h1 = [user("read a")];
    await run(h, opts(h1, { tools: [READ_TOOL] }));
    const live = h.deps.pool.get("ses-1")!;
    await waitForClaims(live);

    const h2 = [...h1, assistantCall("t1", { path: "a" }), toolResult("t1", "file A"), user("steer 1")];
    const second = await run(h, opts(h2, { tools: [READ_TOOL] }));
    expect(finishOf(second).finishReason.unified).toBe("tool-calls");
    await waitFor(() => bridgeTexts(h)[1] === STILL_RUNNING_TEXT);

    const h3 = [...h2, assistantCall("t2", { path: "b" }), toolResult("t2", "late B"), user("steer 2")];
    const badModel = new AgyLanguageModel("claude-sonnet-4-6", h.deps);
    const third = await runModel(badModel, opts(h3, { tools: [READ_TOOL] }));
    expect(errorsOf(third)).toHaveLength(1);
    expect(at(errorsOf(third)).error.message).toContain("unsupported model");

    const fourth = await run(h, opts(h3, { tools: [READ_TOOL] }));
    expect(errorsOf(fourth)).toEqual([]);
    expect(finishOf(fourth).finishReason.unified).toBe("stop");
    expect(textOf(fourth)).toBe("delivered");
    expect(promptTexts(h)).toEqual([
      ["read a"],
      ['<tool-result id="t2">\nlate B\n</tool-result>', "steer 1", "steer 2"],
    ]);
  });

  it("aborts stalled model switches between turns or mid-step without unhandled rejections", async () => {
    const unhandled = trackUnhandledRejections();

    {
      const h = harness([
        INIT,
        AUTH,
        NEW,
        PROMPT_OK,
        { expect: "session/set_model", delayMs: 120, error: { code: -32603, message: "late switch fail" } },
      ]);
      await run(h, opts([user("first")]));
      const switched = new AgyLanguageModel("claude-sonnet-4-6", h.deps);
      const ac = new AbortController();
      const pending = runModel(
        switched,
        opts([user("first"), assistant("ok"), user("second")], { abortSignal: ac.signal }),
      );
      await waitFor(() => h.recv("session/set_model").length === 1);
      ac.abort(new Error("abort switch between turns"));
      const raced = await Promise.race([
        pending.then((parts) => ({ kind: "settled" as const, parts })),
        new Promise<{ kind: "hung" }>((resolve) => setTimeout(() => resolve({ kind: "hung" }), 80)),
      ]);
      expect(raced.kind).toBe("settled");
      if (raced.kind !== "settled") return;
      expect(errorsOf(raced.parts).map((e) => e.error.message)).toEqual(["abort switch between turns"]);
      await new Promise((r) => setTimeout(r, 150));
      expect(unhandled).toEqual([]);
    }

    {
      const waitForClaims = trackClaims();
      const h = harness(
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
          { expect: "session/set_model", delayMs: 120, error: { code: -32603, message: "late step fail" } },
          promptReply("after abort"),
        ],
        { deps: { softTimeoutMs: 40 } },
      );
      const h1 = [user("read a")];
      await run(h, opts(h1, { tools: [READ_TOOL] }));
      const live = h.deps.pool.get("ses-1")!;
      await waitForClaims(live);

      const h2 = [...h1, assistantCall("t1", { path: "a" }), toolResult("t1", "file A"), user("steer 1")];
      await run(h, opts(h2, { tools: [READ_TOOL] }));
      await waitFor(() => bridgeTexts(h)[1] === STILL_RUNNING_TEXT);

      const h3 = [...h2, assistantCall("t2", { path: "b" }), toolResult("t2", "late B"), user("steer 2")];
      const switched = new AgyLanguageModel("claude-sonnet-4-6", h.deps);
      const ac = new AbortController();
      const pending = runModel(switched, opts(h3, { tools: [READ_TOOL], abortSignal: ac.signal }));
      await waitFor(() => h.recv("session/set_model").length === 1);
      ac.abort(new Error("abort step switch"));

      const raced = await Promise.race([
        pending.then((parts) => ({ kind: "settled" as const, parts })),
        new Promise<{ kind: "hung" }>((resolve) => setTimeout(() => resolve({ kind: "hung" }), 80)),
      ]);
      expect(raced.kind).toBe("settled");
      if (raced.kind !== "settled") return;
      expect(errorsOf(raced.parts).map((e) => e.error.message)).toEqual(["abort step switch"]);

      await new Promise((r) => setTimeout(r, 150));
      expect(unhandled).toEqual([]);

      const fourth = await run(h, opts(h3, { tools: [READ_TOOL] }));
      expect(errorsOf(fourth)).toEqual([]);
      expect(finishOf(fourth).finishReason.unified).toBe("stop");
      expect(textOf(fourth)).toBe("after abort");
      expect(promptTexts(h)).toEqual([
        ["read a"],
        ['<tool-result id="t2">\nlate B\n</tool-result>', "steer 1", "steer 2"],
      ]);
    }
  });
});

describe("AgyLanguageModel pre-variant conversations", () => {
  const low = { modelId: "gemini-neon-low", name: "Gemini Neon (Low)" };
  const high = { modelId: "gemini-neon-high", name: "Gemini Neon (High)" };
  const family = catalogModels([low, high]).get("gemini-neon")!;
  const oldSystem =
    "instructions\n\n# Your Model\n- Name: Gemini Neon (Low)\n- Provider ID: google-agy-acp\n- Model ID: gemini-neon-low";
  const currentSystem =
    "instructions\n\n# Your Model\n- Name: Gemini Neon\n- Provider ID: google-agy-acp\n- Model ID: gemini-neon";
  const oldPrompt = [system(oldSystem), user("remember alpha")];
  const reply: LanguageModelV3Message = assistant("ok");
  const next = [system(currentSystem), user("remember alpha"), reply, user("beta")];
  const init = {
    expect: "initialize",
    reply: { protocolVersion: 1, agentCapabilities: { sessionCapabilities: { fork: {} } } },
  };
  const models = { availableModels: [low, high], currentModelId: low.modelId };
  const openOld = { expect: "session/new", reply: { sessionId: "s1", models } };
  const openNew = {
    expect: "session/new",
    reply: { sessionId: "s1", models: { ...models, currentModelId: high.modelId } },
  };
  const firstRun = [init, AUTH, openOld, PROMPT_OK];
  const switched = { expect: "session/set_model", reply: {} };

  it.each(["resume", "fork"])(
    "uses the current identity and reuses the fresh session after expired session/%s",
    async (mode) => {
      const expired = { expect: `session/${mode}`, error: { code: -32002, message: "session not found" } };
      const h = harness(
        { runs: [firstRun, [init, AUTH, expired, openNew, PROMPT_OK, PROMPT_OK]] },
        { modelId: low.modelId },
      );
      await h.model.doGenerate(opts(oldPrompt));
      const old = await savedRecord(h);
      await Effect.runPromise(h.deps.pool.release("ses-1"));
      const key = mode === "fork" ? "child" : "ses-1";
      const headers = { "X-OpenCode-Session-Id": key, ...(mode === "fork" ? { [FORK_HEADER]: "ses-1" } : {}) };
      const model = new AgyLanguageModel(high.modelId, h.deps, family);
      await model.doGenerate(opts(next, { headers }));
      expect(paramsOf(h, expired.expect)._meta.antigravity.systemPrompt.append).toBe(oldSystem);
      expect(paramsOf(h, "session/new", 1)._meta.antigravity.systemPrompt.append).toBe(currentSystem);
      const fresh = await savedRecord(h, key);
      expect(fresh.fingerprint).not.toBe(old.fingerprint);
      expect(fresh.fingerprint).toBe(h.deps.pool.get(key)?.fingerprint);
      expect(promptTexts(h)[1]![0]).toContain("remember alpha");

      await model.doGenerate(opts([...next, reply, user("gamma")], { headers }));
      expect(h.starts()).toHaveLength(2);
      expect(h.recv("session/new")).toHaveLength(2);
      expect(h.recv(expired.expect)).toHaveLength(1);
      expect(promptTexts(h)[2]).toEqual(["gamma"]);
    },
  );

  it.each(["resume", "fork"])(
    "surfaces a model selection failure after session/%s without replaying history",
    async (mode) => {
      const attach = { expect: `session/${mode}`, reply: { sessionId: "s1", models } };
      const rejected = {
        expect: "session/set_model",
        error: { code: -32002, message: "model temporarily unavailable" },
      };
      const h = harness(
        {
          runs: [
            firstRun,
            [init, AUTH, attach, rejected, openNew, PROMPT_OK],
            [init, AUTH, attach, switched, PROMPT_OK],
          ],
        },
        { modelId: low.modelId },
      );
      await h.model.doGenerate(opts(oldPrompt));
      await Effect.runPromise(h.deps.pool.release("ses-1"));
      const headers =
        mode === "fork"
          ? { "X-OpenCode-Session-Id": "child", [FORK_HEADER]: "ses-1" }
          : { "X-OpenCode-Session-Id": "ses-1" };
      const model = new AgyLanguageModel(high.modelId, h.deps, family);
      await expect(model.doGenerate(opts(next, { headers }))).rejects.toThrow("model temporarily unavailable");
      expect(h.recv("session/new")).toHaveLength(1);
      expect(promptTexts(h)).toEqual([["remember alpha"]]);
      await model.doGenerate(opts(next, { headers }));
      expect(h.recv(attach.expect)).toHaveLength(2);
      expect(promptTexts(h)[1]).toEqual(["beta"]);
    },
  );

  it("drains a warm pre-variant MCP turn before switching levels without replay", async () => {
    const h = harness(
      [
        init,
        AUTH,
        openOld,
        {
          expect: "session/prompt",
          callMcp: readCall("t1", "a"),
          notifyAfter: [chunk("ok")],
          reply: END,
        },
        switched,
        PROMPT_OK,
      ],
      { modelId: low.modelId },
    );
    const settings = { tools: [READ_TOOL] };
    const pending = await h.model.doGenerate(opts(oldPrompt, settings));
    expect(pending.finishReason.unified).toBe("tool-calls");
    const model = new AgyLanguageModel(high.modelId, h.deps, family);
    const resumed = [
      system(currentSystem),
      user("remember alpha"),
      assistantCall("t1", { path: "a" }),
      toolResult("t1", "file A"),
    ];
    await model.doGenerate(opts(resumed, settings));
    expect(bridgeTexts(h)).toEqual(["file A"]);
    expect(h.recv("session/set_model")).toHaveLength(0);
    await model.doGenerate(opts([...resumed, reply, user("beta")], settings));
    expect(h.starts()).toHaveLength(1);
    expect(paramsOf(h, "session/set_model").modelId).toBe(high.modelId);
    expect(promptTexts(h)).toEqual([["remember alpha"], ["beta"]]);
  });
});
