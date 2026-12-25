import { type LanguageModelV3Message } from "@ai-sdk/provider";
import { Effect } from "effect";
import { describe, expect, it, vi } from "vitest";
import { STILL_RUNNING_TEXT } from "../../packages/opencode/constants";
import {
  AUTH,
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
  permissionReplies,
  promptReply,
  promptTexts,
  READ_TOOL,
  readCall,
  run,
  savedRecord,
  textDeltas,
  textOf,
  toolResult,
  user,
  waitFor,
} from "./harness";

const toolUpdate = (update: Record<string, unknown>) => ({
  method: "session/update",
  params: { sessionId: "s1", update },
});

const bridgeToolCall = (toolCallId: string, pathArg: string, status?: string) =>
  toolUpdate({
    sessionUpdate: "tool_call",
    toolCallId,
    name: "call_mcp_tool",
    title: "MCP Tool read",
    kind: "execute",
    ...(status ? { status } : {}),
    rawInput: {
      ServerName: "opencode-bridge_bridge",
      ToolName: "read",
      Arguments: { path: pathArg },
    },
  });

const DENIED_BATCH = {
  expect: "session/prompt",
  notify: [
    toolUpdate({ sessionUpdate: "tool_call", toolCallId: "r1", name: "list_resources", rawInput: { Path: "/x/a.md" } }),
    toolUpdate({
      sessionUpdate: "tool_call_update",
      toolCallId: "r1",
      status: "failed",
      rawOutput: "user denied permission",
    }),
    toolUpdate({
      sessionUpdate: "tool_call",
      toolCallId: "r2",
      name: "list_resources",
      status: "failed",
      rawInput: { Path: "/x/b.md" },
    }),
  ],
  reply: END,
};

describe("AgyLanguageModel bridge calls", () => {
  const target = { ServerName: "opencode-bridge_bridge", ToolName: "read" };
  const input = (path: string) => ({ ...target, Arguments: { path } });

  it("ignores incomplete and terminal wrappers without cancelling or stalling a valid call", async () => {
    const h = harness([
      INIT,
      AUTH,
      NEW,
      {
        expect: "session/prompt",
        notify: [
          toolUpdate({ sessionUpdate: "tool_call", toolCallId: "missing", name: "call_mcp_tool" }),
          toolUpdate({ sessionUpdate: "tool_call", toolCallId: "done", name: "call_mcp_tool", status: "failed" }),
          bridgeToolCall("done", "stale"),
        ],
        callMcp: readCall("good", "a"),
        notifyAfter: [chunk("done")],
        reply: END,
      },
    ]);
    const history = [user("read a")];
    const first = await run(h, opts(history, { tools: [READ_TOOL] }));
    expect(errorsOf(first)).toEqual([]);
    expect(first.filter((p) => p.type === "tool-call").map((p) => p.toolCallId)).toEqual(["good"]);
    const second = await run(
      h,
      opts([...history, assistantCall("good", { path: "a" }), toolResult("good", "A")], { tools: [READ_TOOL] }),
    );
    expect(textOf(second)).toBe("done");
    expect(bridgeTexts(h)).toEqual(["A"]);
    expect(h.recv("session/cancel")).toEqual([]);
    expect(h.deps.pool.get("ses-1")!.pending.size).toBe(0);
  });

  const detail = { rawInput: input("a") };
  it.each([
    ["update", { updates: [detail, detail] }],
    ["permission", { permission: detail }],
    ["duplicate", { updates: [{ ...detail, sessionUpdate: "tool_call", name: "call_mcp_tool" }, detail] }],
  ] as const)("recovers a partial wrapper once from a complete %s", async (_, completion) => {
    const h = harness([
      INIT,
      AUTH,
      NEW,
      {
        expect: "session/prompt",
        callMcp: {
          ...readCall("t1", "a"),
          announcement: { ServerName: target.ServerName },
          ...completion,
        },
        notifyAfter: [chunk("done")],
        reply: END,
      },
    ]);
    const history = [user("read a")];
    const first = await run(h, opts(history, { tools: [READ_TOOL] }));
    expect(errorsOf(first)).toEqual([]);
    expect(first.filter((p) => p.type === "tool-call")).toEqual([
      { type: "tool-call", toolCallId: "t1", toolName: "read", input: '{"path":"a"}' },
    ]);
    const second = await run(
      h,
      opts([...history, assistantCall("t1", { path: "a" }), toolResult("t1", "A")], { tools: [READ_TOOL] }),
    );
    expect(textOf(second)).toBe("done");
    expect(bridgeTexts(h)).toEqual(["A"]);
    expect(permissionReplies(h)).toEqual([{ outcome: "selected", optionId: "allow" }]);
  });

  it("rejects incomplete, conflicting, terminal and unknown handoffs without poisoning a sibling", async () => {
    const h = harness([
      INIT,
      AUTH,
      NEW,
      {
        expect: "session/prompt",
        callMcps: [
          {
            ...readCall("split", "a"),
            announcement: { ServerName: target.ServerName },
            permission: { rawInput: { ToolName: "read" } },
          },
          { ...readCall("conflict", "a"), announcement: { ServerName: "other" }, permission: { rawInput: input("a") } },
          { ...readCall("retarget", "a"), permission: { rawInput: input("b") } },
          { ...readCall("bad", "a"), announcement: "not an object" },
          {
            ...readCall("terminal", "a"),
            announcement: null,
            updates: [{ status: "failed" }],
            permission: { rawInput: input("a") },
          },
          {
            ...readCall("unknown", "a"),
            announcement: {},
            permission: { rawInput: { ...input("a"), ToolName: "other" } },
          },
          { ...readCall("stale", "a"), announcement: target, permission: { rawInput: input("a") } },
          {
            ...readCall("invalid", "a"),
            announcement: {},
            permission: { rawInput: { ...target, Arguments: { path: 1 } } },
          },
          { ...readCall("wrongName", "a"), announcement: {}, permission: { name: "read_file", rawInput: input("a") } },
          readCall("good", "b"),
        ],
        notifyAfter: [chunk("done")],
        reply: END,
      },
    ]);
    const history = [user("read b")];
    const first = await run(h, opts(history, { tools: [READ_TOOL] }));
    expect(errorsOf(first)).toEqual([]);
    expect(first.filter((p) => p.type === "tool-call").map((p) => p.toolCallId)).toEqual(["good"]);
    const second = await run(
      h,
      opts([...history, assistantCall("good", { path: "b" }), toolResult("good", "B")], { tools: [READ_TOOL] }),
    );
    expect(textOf(second)).toBe("done");
    expect(bridgeTexts(h)).toEqual(["B"]);
    expect(permissionReplies(h)).toEqual([
      ...Array(9).fill({ outcome: "selected", optionId: "deny" }),
      { outcome: "selected", optionId: "allow" },
    ]);
    expect(h.deps.pool.get("ses-1")!.pending.size).toBe(0);
  });

  it("never authorizes a permission before its announcement or from a previous prompt", async () => {
    const h = harness([
      INIT,
      AUTH,
      NEW,
      { expect: "session/prompt", notify: [bridgeToolCall("old", "a"), chunk("first")], reply: END },
      {
        expect: "session/prompt",
        earlyPermission: { toolCallId: "old" },
        rounds: [
          {
            earlyPermission: { toolCallId: "early", name: "call_mcp_tool", rawInput: input("b") },
            notify: [bridgeToolCall("early", "b"), chunk("second")],
          },
        ],
        reply: END,
      },
    ]);
    const history = [user("before")];
    const options = { tools: [READ_TOOL] };
    expect(textOf(await run(h, opts(history, options)))).toBe("first");
    const second = await run(h, opts([...history, assistant("first"), user("after")], options));
    expect(textOf(second)).toBe("second");
    expect(second.some((p) => p.type === "tool-call")).toBe(false);
    expect(permissionReplies(h)).toEqual(Array(2).fill({ outcome: "selected", optionId: "deny" }));
    expect(h.recv("session/cancel")).toEqual([]);
  });

  it.each([
    ["ID only", { updates: [{ status: "in_progress", rawInput: null }] }],
    ["null input", { permission: { rawInput: null } }],
  ] as const)("delivers the original tool input through an unchanged update (%s)", async (_, unchanged) => {
    const h = harness([
      INIT,
      AUTH,
      NEW,
      {
        expect: "session/prompt",
        callMcp: { ...readCall("t1", "a"), ...unchanged },
        notifyAfter: [chunk("done")],
        reply: END,
      },
    ]);
    const history = [user("read a")];
    const first = await run(h, opts(history, { tools: [READ_TOOL] }));
    const call = first.find((p) => p.type === "tool-call");
    if (!call) throw new Error("Expected a tool call");
    expect(call).toEqual({ type: "tool-call", toolCallId: "t1", toolName: "read", input: '{"path":"a"}' });
    expect(call.providerExecuted).toBeUndefined();
    const f1 = finishOf(first);
    expect(f1.finishReason.unified).toBe("tool-calls");
    expect(f1.usage.inputTokens.total).toBeUndefined();
    expect(f1.usage.outputTokens.total).toBeUndefined();
    await waitFor(() => permissionReplies(h).length === 1);
    expect(permissionReplies(h)).toEqual([{ outcome: "selected", optionId: "allow" }]);

    const second = await run(
      h,
      opts([...history, assistantCall("t1", { path: "a" }), toolResult("t1", "file A")], { tools: [READ_TOOL] }),
    );
    expect(bridgeTexts(h)).toEqual(["file A"]);
    expect(textDeltas(second)).toEqual(["done"]);
    expect(finishOf(second).finishReason.unified).toBe("stop");
    expect(h.recv("session/prompt")).toHaveLength(1);
    expect((await savedRecord(h)).messageHashes).toHaveLength(3);
  });

  it.each([false, true])("concurrent calls preserve issue order (partial: %s)", async (partial) => {
    const h = harness([
      INIT,
      AUTH,
      NEW,
      {
        expect: "session/prompt",
        callMcps: partial
          ? [{ ...readCall("t1", "a"), announcement: {}, updates: [{ rawInput: input("a") }] }, readCall("t2", "b")]
          : [readCall("t1", "a"), readCall("t2", "b")],
        notifyAfter: [chunk("done")],
        reply: END,
      },
    ]);
    const first = await run(h, opts([user("read both")], { tools: [READ_TOOL] }));
    expect(first.filter((p) => p.type === "tool-call").map((p) => [p.toolCallId, p.input])).toEqual([
      ["t1", '{"path":"a"}'],
      ["t2", '{"path":"b"}'],
    ]);
    expect(finishOf(first).finishReason.unified).toBe("tool-calls");

    const live = h.deps.pool.get("ses-1")!;
    const resolve = vi.spyOn(live.pending, "resolve");
    const second = await run(
      h,
      opts(
        [
          user("read both"),
          {
            role: "assistant",
            content: [
              { type: "tool-call", toolCallId: "t1", toolName: "read", input: { path: "a" } },
              { type: "tool-call", toolCallId: "t2", toolName: "read", input: { path: "b" } },
            ],
          },
          {
            role: "tool",
            content: [
              { type: "tool-result", toolCallId: "t2", toolName: "read", output: { type: "text", value: "B" } },
              { type: "tool-result", toolCallId: "t1", toolName: "read", output: { type: "text", value: "A" } },
            ],
          },
        ],
        { tools: [READ_TOOL] },
      ),
    );
    expect(resolve.mock.calls.map((c) => c[0])).toEqual(["t1", "t2"]);
    expect(finishOf(second).finishReason.unified).toBe("stop");
    expect(bridgeTexts(h).sort()).toEqual(["A", "B"]);
  });

  it("prepends a late tool result to the next prompt", async () => {
    const h = harness(
      [INIT, AUTH, NEW, { expect: "session/prompt", callMcp: readCall("t1", "a"), reply: END }, promptReply("thanks")],
      { deps: { softTimeoutMs: 20 } },
    );
    const history = [user("read a")];
    const first = await run(h, opts(history, { tools: [READ_TOOL] }));
    expect(finishOf(first).finishReason.unified).toBe("tool-calls");
    await waitFor(() => bridgeTexts(h)[0] === STILL_RUNNING_TEXT);

    const second = await run(
      h,
      opts([...history, assistantCall("t1", { path: "a" }), toolResult("t1", "late A")], { tools: [READ_TOOL] }),
    );
    expect(finishOf(second).finishReason.unified).toBe("stop");
    const prompts = promptTexts(h);
    expect(prompts).toHaveLength(2);
    expect(prompts[1]![0]).toBe('<tool-result id="t1">\nlate A\n</tool-result>');
    expect((await savedRecord(h)).interrupted).toBe(false);
  });

  it("uses distinct part ids when a follow-up turn runs after draining a resumed turn", async () => {
    const h = harness(
      [
        INIT,
        AUTH,
        NEW,
        {
          expect: "session/prompt",
          callMcp: readCall("t1", "a"),
          notifyAfter: [chunk("thinking...", "agent_thought_chunk"), chunk("waiting")],
          reply: END,
        },
        {
          expect: "session/prompt",
          notify: [chunk("next thought", "agent_thought_chunk"), chunk("thanks")],
          reply: END,
        },
      ],
      { deps: { softTimeoutMs: 20 } },
    );
    const history = [user("read a")];
    const first = await run(h, opts(history, { tools: [READ_TOOL] }));
    expect(finishOf(first).finishReason.unified).toBe("tool-calls");
    await waitFor(() => bridgeTexts(h)[0] === STILL_RUNNING_TEXT);

    const second = await run(
      h,
      opts([...history, assistantCall("t1", { path: "a" }), toolResult("t1", "late A")], { tools: [READ_TOOL] }),
    );
    expect(finishOf(second).finishReason.unified).toBe("stop");
    const startIds = second.filter((p) => p.type === "text-start" || p.type === "reasoning-start").map((p) => p.id);
    expect(startIds).toHaveLength(4);
    expect(new Set(startIds).size).toBe(startIds.length);
  });

  it("late tool-result images reach agy as image blocks", async () => {
    const h = harness(
      [INIT, AUTH, NEW, { expect: "session/prompt", callMcp: readCall("t1", "a"), reply: END }, PROMPT_OK],
      { deps: { softTimeoutMs: 20 } },
    );
    const history = [user("read a")];
    await run(h, opts(history, { tools: [READ_TOOL] }));
    await waitFor(() => bridgeTexts(h)[0] === STILL_RUNNING_TEXT);
    const imageResult: LanguageModelV3Message = {
      role: "tool",
      content: [
        {
          type: "tool-result",
          toolCallId: "t1",
          toolName: "read",
          output: {
            type: "content",
            value: [
              { type: "text", text: "pic" },
              { type: "image-data", data: "AAA", mediaType: "image/png" },
            ],
          },
        },
      ],
    };
    await run(h, opts([...history, assistantCall("t1", { path: "a" }), imageResult], { tools: [READ_TOOL] }));
    const blocks = h.recv("session/prompt")[1]!.message.params.prompt;
    expect(blocks.slice(0, 2)).toEqual([
      { type: "text", text: '<tool-result id="t1">\npic\n</tool-result>' },
      { type: "image", data: "AAA", mimeType: "image/png" },
    ]);
  });

  it("finishes cleanly without emitting tool calls when agy fails bridge calls before parking them and answers", async () => {
    const h = harness([
      INIT,
      AUTH,
      NEW,
      {
        expect: "session/prompt",
        notify: [
          bridgeToolCall("t1", "a"),
          bridgeToolCall("t2", "b"),
          chunk("tool validation failed internally, answering directly", "agent_thought_chunk"),
          chunk("Here is the answer without tools."),
        ],
        reply: END,
      },
      PROMPT_OK,
    ]);

    const firstHistory = [user("check a and b")];
    const first = await run(h, opts(firstHistory, { tools: [READ_TOOL] }));

    expect(errorsOf(first)).toHaveLength(0);
    expect(first.filter((p) => p.type === "tool-call")).toEqual([]);
    expect(textOf(first)).toBe("Here is the answer without tools.");
    expect(finishOf(first).finishReason.unified).toBe("stop");

    const live = h.deps.pool.get("ses-1")!;
    expect(live.turn).toBeUndefined();
    expect(live.pending.size).toBe(0);
    const record = await savedRecord(h);
    expect(record?.interrupted).toBe(false);
    expect(record?.pendingTurn).toBeUndefined();

    const second = await run(
      h,
      opts([...firstHistory, assistant("Here is the answer without tools."), user("thanks")], { tools: [READ_TOOL] }),
    );
    expect(errorsOf(second)).toHaveLength(0);
    expect(textOf(second)).toBe("ok");
    expect(finishOf(second).finishReason.unified).toBe("stop");
    expect(h.recv("session/prompt")).toHaveLength(2);
  });

  it("unblocks a parallel batch when one bridge call parks and siblings fail before parking", async () => {
    const h = harness([
      INIT,
      AUTH,
      NEW,
      {
        expect: "session/prompt",
        notify: [
          bridgeToolCall("t2", "b"),
          toolUpdate({ sessionUpdate: "tool_call_update", toolCallId: "t2", status: "failed" }),
          bridgeToolCall("t3", "c", "failed"),
        ],
        callMcp: readCall("t1", "a"),
        notifyAfter: [chunk("done")],
        reply: END,
      },
    ]);

    const history = [user("read a, b, and c")];
    const first = await run(h, opts(history, { tools: [READ_TOOL] }));
    expect(errorsOf(first)).toHaveLength(0);
    expect(finishOf(first).finishReason.unified).toBe("tool-calls");
    expect(first.filter((p) => p.type === "tool-call").map((p) => p.toolCallId)).toEqual(["t1"]);

    const live = h.deps.pool.get("ses-1")!;
    expect(live.pending.has("t2")).toBe(false);
    expect(live.pending.has("t3")).toBe(false);
    expect(live.pending.has("t1")).toBe(true);

    const second = await run(
      h,
      opts([...history, assistantCall("t1", { path: "a" }), toolResult("t1", "file A")], { tools: [READ_TOOL] }),
    );
    expect(errorsOf(second)).toHaveLength(0);
    expect(textOf(second)).toBe("done");
    expect(finishOf(second).finishReason.unified).toBe("stop");
  });

  it("preserves advertised issue order when parallel bridge calls park out of order", async () => {
    const h = harness([
      INIT,
      AUTH,
      NEW,
      PROMPT_OK,
      {
        expect: "session/prompt",
        notify: [bridgeToolCall("t1", "a"), bridgeToolCall("t2", "b")],
        waitCancel: true,
        reply: { stopReason: "cancelled" },
      },
    ]);
    await run(h, opts([user("warm")], { tools: [READ_TOOL] }));
    const live = h.deps.pool.get("ses-1")!;

    const pending = run(h, opts([user("warm"), assistant("ok"), user("parallel")], { tools: [READ_TOOL] }));
    const turn = await waitFor(() => live.turn?.pendingBridgeParts.size === 2 && live.turn);

    const c2 = live.pending.claim("read", { path: "b" });
    expect([...turn.pendingBridgeParts.keys()]).toEqual(["t1", "t2"]);
    const c1 = live.pending.claim("read", { path: "a" });
    expect(turn.pendingBridgeParts.size).toBe(0);
    const parts = await pending;
    expect(errorsOf(parts)).toEqual([]);
    expect(finishOf(parts).finishReason.unified).toBe("tool-calls");
    expect(parts.filter((part) => part.type === "tool-call").map((part) => part.toolCallId)).toEqual(["t1", "t2"]);

    live.cancelTurn();
    await Promise.all([c1, c2, Effect.runPromise(turn.done)]);
  });

  it("withdraws an already parked sibling that fails while waiting for an earlier call", async () => {
    const h = harness([
      INIT,
      AUTH,
      NEW,
      PROMPT_OK,
      {
        expect: "session/prompt",
        notify: [bridgeToolCall("t1", "a"), bridgeToolCall("t2", "b")],
        waitCancel: true,
        reply: { stopReason: "cancelled" },
      },
    ]);
    await run(h, opts([user("warm")], { tools: [READ_TOOL] }));
    const live = h.deps.pool.get("ses-1")!;
    const pending = run(h, opts([user("warm"), assistant("ok"), user("parallel")], { tools: [READ_TOOL] }));
    const turn = await waitFor(() => live.turn?.pendingBridgeParts.size === 2 && live.turn);
    const sibling = live.pending.claim("read", { path: "b" });
    turn.receive({ sessionUpdate: "tool_call_update", toolCallId: "t2", status: "failed" }, live.pending, live.bridge);
    const first = live.pending.claim("read", { path: "a" });
    const parts = await pending;
    expect(parts.filter((part) => part.type === "tool-call").map((part) => part.toolCallId)).toEqual(["t1"]);
    expect(live.pending.has("t2")).toBe(false);
    expect((await sibling).isError).toBe(true);
    live.cancelTurn();
    await Promise.all([first, Effect.runPromise(turn.done)]);
  });
});

describe("AgyLanguageModel tool permissions", () => {
  it("rejects an unlisted built-in tool and cancels the turn", async () => {
    const h = harness([
      INIT,
      AUTH,
      NEW,
      {
        expect: "session/prompt",
        toolCall: { name: "run_command", toolCallId: "r1", rawInput: { cmd: "ls" } },
        reply: END,
      },
    ]);
    const parts = await run(h, opts([user("ls")], { tools: [READ_TOOL] }));
    const errors = errorsOf(parts);
    expect(errors).toHaveLength(1);
    expect(at(errors).error.message).toContain("run_command");
    expect(parts.some((p) => p.type === "tool-call")).toBe(false);
    await waitFor(() => h.recv("session/cancel").length === 1);
    await waitFor(() => permissionReplies(h).length === 1);
    expect(permissionReplies(h)).toEqual([{ outcome: "selected", optionId: "deny" }]);
    expect(h.deps.log).toHaveBeenCalledWith("warn", expect.stringContaining("run_command"));
    expect((await savedRecord(h)).interrupted).toBe(true);
  });

  it("cancels a stale read_file call and points the model at OpenCode read", async () => {
    const h = harness([
      INIT,
      AUTH,
      NEW,
      {
        expect: "session/prompt",
        toolCall: { name: "read_file", toolCallId: "rf1", rawInput: { Path: ".env" } },
        reply: END,
      },
    ]);
    const parts = await run(h, opts([user("read .env")], { tools: [READ_TOOL] }));
    const errors = errorsOf(parts);
    expect(errors).toHaveLength(1);
    expect(at(errors).error.message).toContain("read_file");
    expect(at(errors).error.message).toContain("use the OpenCode read tool through call_mcp_tool");
    expect(parts.some((p) => p.type === "tool-call")).toBe(false);
    await waitFor(() => h.recv("session/cancel").length === 1);
  });

  it("rejects tool calls to another MCP server", async () => {
    const h = harness([
      INIT,
      AUTH,
      NEW,
      {
        expect: "session/prompt",
        callMcp: { tool: "search", serverName: "lean-ctx_server", args: { q: "x" }, toolCallId: "f1" },
        notifyAfter: [chunk("could not")],
        reply: END,
      },
    ]);
    const parts = await run(h, opts([user("search")], { tools: [READ_TOOL] }));
    expect(permissionReplies(h)).toEqual([{ outcome: "selected", optionId: "deny" }]);
    const calls = parts.filter((p) => p.type === "tool-call");
    expect(calls).toHaveLength(1);
    expect(calls[0]).toMatchObject({ toolName: "lean-ctx_server/search", providerExecuted: true });
    const result = parts.find((p) => p.type === "tool-result");
    expect(result).toMatchObject({ toolCallId: "f1", isError: true });
    expect(finishOf(parts).finishReason.unified).toBe("stop");
    expect(h.deps.log).toHaveBeenCalledWith("warn", expect.stringContaining("call_mcp_tool"));
  });

  it("shows allowed built-ins as provider-executed calls", async () => {
    const h = harness([
      INIT,
      AUTH,
      NEW,
      {
        expect: "session/prompt",
        toolCall: { name: "manage_task", toolCallId: "b1", rawInput: { action: "list" }, output: "contents" },
        reply: END,
      },
    ]);
    const parts = await run(h, opts([user("read")]));
    expect(parts.find((p) => p.type === "tool-call")).toMatchObject({
      toolName: "manage_task",
      providerExecuted: true,
    });
    expect(parts.find((p) => p.type === "tool-result")).toMatchObject({ toolCallId: "b1", result: "contents" });
    expect(finishOf(parts).finishReason.unified).toBe("stop");
  });

  it("continues once in the same step when agy ends the turn after a denied built-in batch", async () => {
    const h = harness([INIT, AUTH, NEW, DENIED_BATCH, PROMPT_OK]);
    const parts = await run(h, opts([user("hello")]));
    expect(errorsOf(parts)).toHaveLength(0);
    expect(textOf(parts)).toBe("ok");
    expect(finishOf(parts).finishReason.unified).toBe("stop");
    const prompts = h.recv("session/prompt");
    expect(prompts).toHaveLength(2);
    const nudge = JSON.stringify(at(prompts, 1).message.params.prompt);
    expect(nudge).toContain("list_resources");
    expect(nudge).toContain("use the OpenCode read tool through call_mcp_tool");
    expect(nudge).not.toContain("only works inside the workspace");
    const results = parts.filter((p) => p.type === "tool-result");
    expect(results.map((r) => r.toolCallId)).toEqual(["r1", "r2"]);
  });

  it("continues only once per step", async () => {
    const again = {
      ...DENIED_BATCH,
      notify: [toolUpdate({ sessionUpdate: "tool_call", toolCallId: "r3", name: "list_resources", status: "failed" })],
    };
    const h = harness([INIT, AUTH, NEW, DENIED_BATCH, again]);
    const parts = await run(h, opts([user("hello")]));
    expect(h.recv("session/prompt")).toHaveLength(2);
    expect(finishOf(parts).finishReason.unified).toBe("stop");
  });

  it("continues once when a resumed turn ends after a denied built-in batch", async () => {
    const h = harness([
      INIT,
      AUTH,
      NEW,
      {
        expect: "session/prompt",
        callMcp: readCall("t1", "a"),
        notifyAfter: DENIED_BATCH.notify,
        reply: END,
      },
      PROMPT_OK,
    ]);
    const history = [user("read a")];
    await run(h, opts(history, { tools: [READ_TOOL] }));
    const second = await run(
      h,
      opts([...history, assistantCall("t1", { path: "a" }), toolResult("t1", "file A")], { tools: [READ_TOOL] }),
    );
    expect(errorsOf(second)).toHaveLength(0);
    expect(textOf(second)).toBe("ok");
    expect(finishOf(second).finishReason.unified).toBe("stop");
    const prompts = h.recv("session/prompt");
    expect(prompts).toHaveLength(2);
    expect(JSON.stringify(at(prompts, 1).message.params.prompt)).toContain("OpenCode read tool");
  });

  it("does not continue when agy answered after the failed call", async () => {
    const h = harness([
      INIT,
      AUTH,
      NEW,
      { ...DENIED_BATCH, notify: [...DENIED_BATCH.notify, chunk("cannot read it")] },
    ]);
    const parts = await run(h, opts([user("hello")]));
    expect(h.recv("session/prompt")).toHaveLength(1);
    expect(finishOf(parts).finishReason.unified).toBe("stop");
  });
});
