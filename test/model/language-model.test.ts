import path from "node:path";
import { APICallError } from "@ai-sdk/provider";
import { Effect } from "effect";
import { describe, expect, it, vi } from "vitest";
import { AgyAcpError, BRIDGE_NOT_CONNECTED_TEXT, TOS_DISABLED_TEXT } from "../../packages/opencode/errors";
import {
  AUTH,
  assistant,
  assistantCall,
  at,
  chunk,
  END,
  errorsOf,
  finishOf,
  harness,
  INIT,
  maybeFinish,
  NEW,
  opts,
  PROMPT_OK,
  paramsOf,
  promptReply,
  promptTexts,
  READ_TOOL,
  readCall,
  run,
  savedRecord,
  system,
  THINK_ONLY,
  textDeltas,
  toolResult,
  user,
  waitFor,
} from "./harness";

function assertApiError(error: unknown): asserts error is APICallError & { cause: AgyAcpError; responseBody: string } {
  if (
    !APICallError.isInstance(error) ||
    !(error.cause instanceof AgyAcpError) ||
    typeof error.responseBody !== "string"
  ) {
    throw new Error("Expected API call failure with provider cause and response body", { cause: error });
  }
}

describe("AgyLanguageModel AI SDK contract", () => {
  it("streams text and finishes the turn", async () => {
    let logExistedAtInstall = true;
    const h = harness(
      [
        INIT,
        AUTH,
        NEW,
        {
          expect: "session/prompt",
          notify: [chunk("thinking", "agent_thought_chunk"), chunk("Hel"), chunk("lo")],
          reply: END,
        },
      ],
      { env: {} },
    );
    h.deps.ensurePlugin = vi.fn(() =>
      Effect.sync(() => {
        logExistedAtInstall = h.starts().length > 0;
        return path.join(h.dir, "agy");
      }),
    );
    expect(h.model.specificationVersion).toBe("v3");
    expect(h.model.provider).toBe("google-agy-acp");
    expect(h.model.modelId).toBe("m1");
    expect(h.model.supportedUrls).toEqual({});

    const parts = await run(
      h,
      opts([system("You are OpenCode."), system("Be terse."), user("hi")], { tools: [READ_TOOL] }),
    );
    expect(parts[0]).toEqual({ type: "stream-start", warnings: [] });
    expect(textDeltas(parts)).toEqual(["Hel", "lo"]);
    expect(parts.some((p) => p.type === "reasoning-delta")).toBe(true);
    expect(parts.filter((p) => p.type === "text-start")).toHaveLength(1);
    expect(parts.filter((p) => p.type === "text-end")).toHaveLength(1);
    const finish = finishOf(parts);
    expect(finish.finishReason).toEqual({ unified: "stop", raw: "end_turn" });
    expect(finish.usage.inputTokens.total).toBe(10);
    expect(finish.usage.outputTokens.reasoning).toBe(1);
    expect(parts[parts.length - 1]!.type).toBe("finish");

    expect(h.deps.ensurePlugin).toHaveBeenCalledTimes(1);
    expect(logExistedAtInstall).toBe(false);
    const start = at(h.starts());
    expect(start.argv).toEqual(["acp", "--agent", "opencode"]);
    expect(start.env.AGY_ACP_BRIDGE_URL).toMatch(/^http:\/\/127\.0\.0\.1:\d+\/mcp$/);
    expect(start.env.AGY_ACP_BRIDGE_TOKEN).toBe("set");
    const newParams = paramsOf(h, "session/new");
    expect(newParams.mcpServers).toEqual([]);
    const append: string = newParams._meta.antigravity.systemPrompt.append;
    expect(append.startsWith("You are OpenCode.\n\nBe terse.")).toBe(true);
    expect(append).toContain("- read(path: string): Read a file");
    expect(paramsOf(h, "authenticate")).toEqual({ methodId: "oauth-personal" });
    expect(promptTexts(h)).toEqual([["hi"]]);

    const record = await savedRecord(h);
    expect(record).toMatchObject({ agySessionId: "s1", interrupted: false });
    expect(record.messageHashes).toHaveLength(1);
  });

  it("doGenerate collects the stream", async () => {
    const h = harness([
      INIT,
      AUTH,
      NEW,
      {
        expect: "session/prompt",
        notify: [chunk("hmm", "agent_thought_chunk"), chunk("a"), chunk("b")],
        callMcp: readCall("t1", "a"),
        reply: END,
      },
    ]);
    const res = await h.model.doGenerate(opts([user("hi")], { tools: [READ_TOOL], temperature: 0.2 }));
    expect(res.content).toEqual([
      { type: "reasoning", text: "hmm" },
      { type: "text", text: "ab" },
      { type: "tool-call", toolCallId: "t1", toolName: "read", input: '{"path":"a"}' },
    ]);
    expect(res.finishReason.unified).toBe("tool-calls");
    expect(res.warnings).toEqual([{ type: "unsupported", feature: "temperature" }]);
  });

  it("doGenerate throws the stream error", async () => {
    const h = harness([INIT, AUTH, NEW], {
      deps: { ensurePlugin: vi.fn(() => Effect.fail(new Error("install failed"))) },
    });
    await expect(h.model.doGenerate(opts([user("hi")]))).rejects.toThrow("install failed");
  });

  it("warns about unsupported settings and provider tools", async () => {
    const h = harness([INIT, AUTH, NEW, PROMPT_OK]);
    const parts = await run(
      h,
      opts([user("hi")], {
        temperature: 0.5,
        topP: 0.9,
        topK: 3,
        presencePenalty: 1,
        frequencyPenalty: 1,
        seed: 1,
        stopSequences: ["x"],
        maxOutputTokens: 10,
        responseFormat: { type: "json" },
        tools: [{ type: "provider", id: "google.search", name: "search", args: {} }],
      }),
    );
    const start = parts[0];
    if (start?.type !== "stream-start") throw new Error("Expected a stream-start part");
    expect(start.warnings.map((w) => ("feature" in w ? w.feature : undefined))).toEqual([
      "maxOutputTokens",
      "temperature",
      "stopSequences",
      "topP",
      "topK",
      "presencePenalty",
      "frequencyPenalty",
      "seed",
      "responseFormat",
      "provider-defined tool search",
    ]);
    expect(start.warnings.every((w) => w.type === "unsupported")).toBe(true);
    const promptParams = paramsOf(h, "session/prompt");
    expect(JSON.stringify(promptParams)).not.toContain("temperature");
  });

  it("finishes without prompting when there is nothing to send", async () => {
    const h = harness([INIT, AUTH, NEW, PROMPT_OK]);
    const history = [user("hi")];
    await run(h, opts(history));
    const parts = await run(h, opts([...history, assistant("hello")]));
    const finish = finishOf(parts);
    expect(finish.finishReason.unified).toBe("stop");
    expect(finish.usage.inputTokens.total).toBe(0);
    expect(h.recv("session/prompt")).toHaveLength(1);
  });

  it("uses the active Gemini key instead of an inherited Google key", async () => {
    const h = harness([INIT, { expect: "authenticate", reply: {} }, NEW, PROMPT_OK], {
      env: { GOOGLE_API_KEY: "g" },
      deps: { auth: () => Effect.succeed({ method: "gemini-api-key", apiKey: "k", identity: "key:c1" }) },
    });
    await run(h, opts([user("hi")]));
    const env = at(h.starts()).env;
    expect(env.GEMINI_API_KEY).toBe("set");
    expect(env.GOOGLE_API_KEY).toBe("unset");
    expect(paramsOf(h, "authenticate")).toEqual({ methodId: "gemini-api-key" });
  });

  it("keeps the primary session open and records its history", async () => {
    const h = harness([INIT, AUTH, NEW, promptReply("Hi")]);
    const parts = await run(
      h,
      opts([user("hello")], {
        headers: { "X-OpenCode-Session-Id": "ses-1", "X-OpenCode-Request-Kind": "primary" },
      }),
    );
    expect(errorsOf(parts)).toHaveLength(0);
    expect(h.recv("session/close")).toHaveLength(0);
    expect((await savedRecord(h)).agySessionId).toBe("s1");
  });
});

describe("AgyLanguageModel errors", () => {
  it("reports an error if the bridge never connects", async () => {
    const h = harness([INIT, AUTH, NEW], { env: { FAKE_ACP_SKIP_BRIDGE: "1" }, deps: { bridgeConnectTimeoutMs: 50 } });
    const parts = await run(h, opts([user("hi")], { tools: [READ_TOOL] }));
    const errors = errorsOf(parts);
    expect(errors).toHaveLength(1);
    expect(at(errors).error.message).toBe(BRIDGE_NOT_CONNECTED_TEXT);
    expect(h.recv("session/prompt")).toHaveLength(0);
    expect(h.deps.pool.get("ses-1")).toBeUndefined();
    await waitFor(() => h.entries().length > 0);
  });

  it("reports agy's 429 give-up text as one rate_limited APICallError", async () => {
    const retry =
      "\n⚠ API error (attempt 1): RESOURCE_EXHAUSTED (code 429): Resource has been exhausted (e.g. check quota).\n";
    const final = "\n⚠ RESOURCE_EXHAUSTED (code 429): Resource has been exhausted (e.g. check quota).\n";
    const h = harness([
      INIT,
      AUTH,
      NEW,
      { expect: "session/prompt", notify: [chunk(retry), chunk(final)], reply: END },
    ]);
    const parts = await run(h, opts([user("hi")]));
    const errors = errorsOf(parts);
    expect(errors).toHaveLength(1);
    const err = at(errors).error;
    assertApiError(err);
    expect(err.statusCode).toBe(429);
    expect(err.isRetryable).toBe(false);
    expect(err.cause).toBeInstanceOf(AgyAcpError);
    expect(err.cause.code).toBe("rate_limited");
    expect(JSON.parse(err.responseBody).error.code).toBe("rate_limit_exceeded");
    expect(err.message).toContain("RESOURCE_EXHAUSTED (code 429)");
    expect(err.message).toContain("agy already retried");
    expect(parts.filter((p) => p.type === "text-delta")).toHaveLength(0);
    expect(maybeFinish(parts)).toBeUndefined();
    expect((await savedRecord(h)).interrupted).toBe(true);
  });

  it.each([
    [
      "\n⚠ 5-hour usage limit reached\n",
      "agy reported 5-hour usage limit reached. Wait for the quota to reset or switch model.",
    ],
    [
      "\n⚠ third-party quota reached\n",
      "agy reported third-party quota reached. Wait for the quota to reset or switch model.",
    ],
    [
      "\n⚠ NON_RETRYABLE_QUOTA_EXCEEDED: quota exhausted\n",
      "agy reported NON_RETRYABLE_QUOTA_EXCEEDED: quota exhausted. Wait for the quota to reset or switch model.",
    ],
  ])(
    "reports non-retryable quota warning %j as quota_exceeded APICallError without claiming a retry",
    async (final, expected) => {
      const h = harness([INIT, AUTH, NEW, promptReply(final)]);
      const parts = await run(h, opts([user("hi")]));
      const errors = errorsOf(parts);
      expect(errors).toHaveLength(1);
      const err = at(errors).error;
      assertApiError(err);
      expect(err.statusCode).toBe(429);
      expect(err.isRetryable).toBe(false);
      expect(err.cause).toBeInstanceOf(AgyAcpError);
      expect(err.cause.code).toBe("rate_limited");
      expect(JSON.parse(err.responseBody).error.code).toBe("quota_exceeded");
      expect(err.message).toBe(expected);
      expect(parts.filter((p) => p.type === "text-delta")).toHaveLength(0);
      expect(maybeFinish(parts)).toBeUndefined();
      expect((await savedRecord(h)).interrupted).toBe(true);
    },
  );

  it("attaches retry-after header and local reset time for quota warnings with ISO UTC timestamp", async () => {
    const nowMs = Date.parse("2026-12-21T22:00:00Z");
    const final = "\n⚠ 5-hour usage limit reached. Resets at 2026-12-21T23:30:00Z\n";
    const h = harness([INIT, AUTH, NEW, promptReply(final)], {
      deps: { now: () => nowMs },
    });
    const parts = await run(h, opts([user("hi")]));
    const errors = errorsOf(parts);
    expect(errors).toHaveLength(1);
    const err = at(errors).error;
    assertApiError(err);
    expect(err.statusCode).toBe(429);
    expect(err.responseHeaders).toEqual({ "retry-after": "5400" });
    expect(err.message).toContain("(resets ");
    expect(err.cause).toBeInstanceOf(AgyAcpError);
    expect(err.cause.code).toBe("rate_limited");
    expect(JSON.parse(err.responseBody).error.code).toBe("quota_exceeded");
  });

  it("emits APICallError 401 for auth_required and 400 for invalid_prompt", async () => {
    const hAuth = harness([
      INIT,
      { expect: "authenticate", error: { code: -32000, message: "Authentication required" } },
    ]);
    const authParts = await run(hAuth, opts([user("hi")]));
    const authErr = errorsOf(authParts)[0]?.error;
    assertApiError(authErr);
    expect(authErr.statusCode).toBe(401);
    expect(authErr.isRetryable).toBe(false);
    expect(authErr.cause).toBeInstanceOf(AgyAcpError);
    expect(authErr.cause.code).toBe("auth_required");

    const hPrompt = harness([
      INIT,
      AUTH,
      NEW,
      { expect: "session/prompt", error: { code: -32602, message: "Invalid prompt: exceeds token limit" } },
    ]);
    const promptParts = await run(hPrompt, opts([user("hi")]));
    const promptErr = errorsOf(promptParts)[0]?.error;
    assertApiError(promptErr);
    expect(promptErr.statusCode).toBe(400);
    expect(promptErr.isRetryable).toBe(false);
    expect(promptErr.cause).toBeInstanceOf(AgyAcpError);
    expect(promptErr.cause.code).toBe("invalid_prompt");
    expect(JSON.parse(promptErr.responseBody).error.code).toBe("context_length_exceeded");
  });

  it("reports a plugin installation failure", async () => {
    const h = harness([INIT, AUTH, NEW], {
      deps: { ensurePlugin: vi.fn(() => Effect.fail(new Error("install failed"))) },
    });
    const parts = await run(h, opts([user("hi")]));
    const errors = errorsOf(parts);
    expect(errors).toHaveLength(1);
    expect(at(errors).error.message).toContain("install failed");
    expect(at(errors).error).toMatchObject({ code: "plugin_install" });
    expect(h.starts()).toHaveLength(0);
  });

  it("reports a terms-of-service suspension as a non-retryable 403", async () => {
    const h = harness([
      INIT,
      AUTH,
      NEW,
      {
        expect: "session/prompt",
        error: { code: -32603, message: "Gemini is disabled in this account for violation of Terms of Service." },
      },
    ]);
    const parts = await run(h, opts([user("hi")]));
    const errors = errorsOf(parts);
    expect(errors).toHaveLength(1);
    const err = at(errors).error;
    assertApiError(err);
    expect(err.statusCode).toBe(403);
    expect(err.isRetryable).toBe(false);
    expect(err.message).toBe(TOS_DISABLED_TEXT);
    expect(err.cause).toBeInstanceOf(AgyAcpError);
    expect(err.cause.code).toBe("tos_disabled");
    expect((await savedRecord(h)).interrupted).toBe(true);
    expect(h.deps.pool.get("ses-1")).toBeDefined();
  });

  it("reports an empty reply when a primary turn ends with thinking only", async () => {
    const h = harness([INIT, AUTH, NEW, THINK_ONLY]);
    const parts = await run(h, opts([user("hello")]));
    const errors = errorsOf(parts);
    expect(errors).toHaveLength(1);
    expect(at(errors).error).toMatchObject({ code: "empty_reply" });
    expect(maybeFinish(parts)).toBeUndefined();
    expect(h.starts()).toHaveLength(1);
    expect((await savedRecord(h)).interrupted).toBe(true);
  });

  it("reports an empty reply when a post-tool resumed turn ends with thinking only", async () => {
    const h = harness([
      INIT,
      AUTH,
      NEW,
      {
        expect: "session/prompt",
        callMcp: readCall("t1", "a"),
        notifyAfter: [chunk("hmm", "agent_thought_chunk")],
        reply: END,
      },
    ]);
    const history = [user("read a")];
    const first = await run(h, opts(history, { tools: [READ_TOOL] }));
    expect(finishOf(first).finishReason.unified).toBe("tool-calls");

    const second = await run(
      h,
      opts([...history, assistantCall("t1", { path: "a" }), toolResult("t1", "file A")], { tools: [READ_TOOL] }),
    );
    const errors = errorsOf(second);
    expect(errors).toHaveLength(1);
    expect(at(errors).error).toMatchObject({ code: "empty_reply" });
    expect(maybeFinish(second)).toBeUndefined();
    expect((await savedRecord(h)).interrupted).toBe(true);
  });
});
