import { mkdirSync, writeFileSync } from "node:fs";
import path from "node:path";
import { type LanguageModelV3StreamPart } from "@ai-sdk/provider";
import { describe, expect, it, onTestFinished, vi } from "vitest";
import { decidePermission } from "../../packages/opencode/bridge/permission";
import { McpBridge } from "../../packages/opencode/bridge/server";
import { AGY_SIDE_SPAWN_ARGS, MAX_PROMPT_BYTES, SIDE_POOL_KEY } from "../../packages/opencode/constants";
import { COMPACTION_SYSTEM_TEXT, SIDE_CALL_SYSTEM_TEXT } from "../../packages/opencode/model/side";
import {
  AUTH,
  assistantCall,
  at,
  CLOSE,
  chunk,
  collect,
  END,
  errorsOf,
  finishOf,
  harness,
  INIT,
  maybeFinish,
  NEW,
  newSession,
  opts,
  paramsOf,
  permissionReplies,
  promptReply,
  READ_TOOL,
  readCall,
  run,
  sideHeaders,
  system,
  THINK_ONLY,
  textOf,
  toolResult,
  user,
} from "./harness";

describe("AgyLanguageModel side call prompts and isolation", () => {
  it.each([
    { request: "a request without headers", headers: {} },
    { request: "a primary request without a session", headers: { "X-OpenCode-Request-Kind": "primary" } },
    {
      request: "a title request with a session",
      headers: { "X-OpenCode-Session-Id": "ses-1", "X-OpenCode-Request-Kind": "title" },
    },
  ])("runs $request on the side process without tools or history writes", async ({ headers }) => {
    const h = harness([INIT, AUTH, NEW, promptReply("Title"), CLOSE]);
    const save = vi.spyOn(h.deps.store, "set");
    const parts = await run(h, opts([system("Generate a title"), user("hello")], { tools: [READ_TOOL], headers }));
    expect(errorsOf(parts)).toHaveLength(0);
    expect(finishOf(parts).finishReason.unified).toBe("stop");
    const start = at(h.starts());
    expect(start.argv).toEqual([...AGY_SIDE_SPAWN_ARGS]);
    expect(start.env.AGY_ACP_BRIDGE_URL).toBe("unset");
    expect(start.env.AGY_ACP_BRIDGE_TOKEN).toBe("unset");
    expect(h.bridge("tools/list")).toHaveLength(0);
    expect(h.bridge("tools/call")).toHaveLength(0);
    const warm = h.deps.pool.get(SIDE_POOL_KEY);
    expect(warm).toBeDefined();
    expect(warm!.bridge).toBeUndefined();
    expect(warm!.agySessionId).toBeUndefined();
    expect(h.recv("session/new")).toHaveLength(1);
    expect(h.recv("session/close")).toHaveLength(1);
    expect(save).not.toHaveBeenCalled();
    const append = paramsOf(h, "session/new")._meta.antigravity.systemPrompt.append;
    expect(append.startsWith("Generate a title\n\n")).toBe(true);
    expect(append).toContain(SIDE_CALL_SYSTEM_TEXT);
  });

  it("replaces the caller system prompt in compaction side calls", async () => {
    const h = harness([INIT, AUTH, NEW, promptReply("## Objective"), CLOSE]);
    const parts = await run(h, opts([system("You are an explorer"), user("hello")], sideHeaders("compaction")));
    expect(errorsOf(parts)).toHaveLength(0);
    const append = paramsOf(h, "session/new")._meta.antigravity.systemPrompt.append;
    expect(append).toBe(`${COMPACTION_SYSTEM_TEXT}\n\n${SIDE_CALL_SYSTEM_TEXT}`);
    expect(append).not.toContain("You are an explorer");
  });

  it("keeps the caller system prompt and skips compaction text in title side calls", async () => {
    const h = harness([INIT, AUTH, NEW, promptReply("T"), CLOSE]);
    await run(h, opts([system("Generate a title"), user("hello")], sideHeaders("title")));
    const append = paramsOf(h, "session/new")._meta.antigravity.systemPrompt.append;
    expect(append).not.toContain(COMPACTION_SYSTEM_TEXT);
    expect(append).toContain("Generate a title");
    expect(append).toContain(SIDE_CALL_SYSTEM_TEXT);
  });

  it("budgets compaction side-call prompts so the trailing template survives under MAX_PROMPT_BYTES", async () => {
    const h = harness([INIT, AUTH, NEW, promptReply("## Objective\nDone"), CLOSE]);
    const template = "<template>\n## Objective\n## Work State\n## Next Move\n</template>";
    const parts = await run(
      h,
      opts(
        [
          system("Huge primary system prompt"),
          user("initial task"),
          assistantCall("c1", { path: "big.log" }),
          toolResult("c1", "x".repeat(250_000)),
          user(template),
        ],
        sideHeaders("compaction"),
      ),
    );
    expect(errorsOf(parts)).toHaveLength(0);
    const promptBlocks = paramsOf(h, "session/prompt").prompt;
    const totalBytes = promptBlocks.reduce((sum, b, i) => {
      if (typeof b.text !== "string") throw new Error("Expected text-only compaction blocks");
      return sum + Buffer.byteLength(b.text, "utf8") + (i > 0 ? 2 : 0);
    }, 0);
    expect(totalBytes).toBeLessThanOrEqual(MAX_PROMPT_BYTES);
    expect(promptBlocks[promptBlocks.length - 1]).toEqual({ type: "text", text: template });
  });

  it("side calls never start a bridge or send bridge traffic even when tools are passed", async () => {
    const startSpy = vi.spyOn(McpBridge, "acquire");
    onTestFinished(() => startSpy.mockRestore());
    const h = harness([INIT, AUTH, NEW, promptReply("Title"), CLOSE], {
      env: { AGY_ACP_BRIDGE_URL: "http://127.0.0.1:9999/mcp", AGY_ACP_BRIDGE_TOKEN: "stale-tok" },
    });
    const parts = await run(
      h,
      opts([system("Generate a title"), user("hello")], {
        tools: [READ_TOOL],
        headers: { "X-OpenCode-Session-Id": "ses-1", "X-OpenCode-Request-Kind": "title" },
      }),
    );
    expect(errorsOf(parts)).toHaveLength(0);
    expect(finishOf(parts).finishReason.unified).toBe("stop");
    expect(startSpy).not.toHaveBeenCalled();
    expect(at(h.starts()).argv).toEqual([...AGY_SIDE_SPAWN_ARGS]);
    expect(at(h.starts()).env.AGY_ACP_BRIDGE_URL).toBe("unset");
    expect(at(h.starts()).env.AGY_ACP_BRIDGE_TOKEN).toBe("unset");
    expect(h.bridge("tools/list")).toHaveLength(0);
    expect(h.bridge("tools/call")).toHaveLength(0);
    expect(h.deps.pool.get(SIDE_POOL_KEY)?.bridge).toBeUndefined();
  });

  it("rejects every permission request unconditionally in a side call", async () => {
    const h = harness([
      INIT,
      AUTH,
      NEW,
      {
        expect: "session/prompt",
        callMcp: readCall("t1", "a"),
        notifyAfter: [chunk("Title")],
        reply: END,
      },
      CLOSE,
    ]);
    const parts = await run(
      h,
      opts([system("Generate a title"), user("hello")], { tools: [READ_TOOL], ...sideHeaders("title") }),
    );
    expect(errorsOf(parts)).toHaveLength(0);
    expect(textOf(parts)).toBe("Title");
    expect(finishOf(parts).finishReason.unified).toBe("stop");
    expect(parts.some((p) => p.type === "tool-call")).toBe(false);
    expect(permissionReplies(h)).toEqual([{ outcome: "selected", optionId: "deny" }]);
    expect(h.bridge("tools/call")).toHaveLength(0);
    expect(h.deps.log).toHaveBeenCalledWith("warn", expect.stringContaining("call_mcp_tool"));

    const warm = h.deps.pool.get(SIDE_POOL_KEY)!;
    const handler = warm.proc["permissionHandler"]!;
    vi.stubEnv("XDG_DATA_HOME", h.dir);
    onTestFinished(async () => {
      vi.unstubAllEnvs();
    });
    const outDir = path.join(h.dir, "opencode", "tool-output");
    mkdirSync(outDir, { recursive: true });
    const outFile = path.join(outDir, "side-perm-test.txt");
    writeFileSync(outFile, "secret");

    const readReq = {
      sessionId: "s1",
      toolCall: { toolCallId: "rf-1", name: "read_file", rawInput: { Path: outFile } },
      options: [
        { optionId: "allow", kind: "allow_once" as const },
        { optionId: "deny", kind: "reject_once" as const },
      ],
    };
    expect(decidePermission(readReq).allowed).toBe(false);
    const deniedRead = await handler(readReq);
    expect(deniedRead).toEqual({ outcome: { outcome: "selected", optionId: "deny" } });
    expect(h.deps.log).toHaveBeenCalledWith("warn", expect.stringContaining("read_file"));

    const cancelledNoReject = await handler({
      sessionId: "s1",
      toolCall: { toolCallId: "rf-2" },
      options: [{ optionId: "allow", kind: "allow_once" }],
    });
    expect(cancelledNoReject).toEqual({ outcome: { outcome: "cancelled" } });
    expect(h.deps.log).toHaveBeenCalledWith("warn", expect.stringContaining("(unknown)"));
  });
});

describe("AgyLanguageModel side call retries", () => {
  it("retries a side call once on the same warm process when agy answers with thinking only", async () => {
    const h = harness([INIT, AUTH, NEW, THINK_ONLY, CLOSE, newSession("s2"), promptReply("Title", "s2"), CLOSE]);
    const parts = await run(h, opts([system("Generate a title"), user("hello")], sideHeaders("title")));
    expect(errorsOf(parts)).toHaveLength(0);
    expect(textOf(parts)).toBe("Title");
    expect(finishOf(parts).finishReason.unified).toBe("stop");
    expect(h.starts()).toHaveLength(1);
    expect(h.recv("session/new")).toHaveLength(2);
    expect(h.recv("session/close")).toHaveLength(2);
    expect(h.recv("session/close").map((e) => e.message.params.sessionId)).toEqual(["s1", "s2"]);
  });

  it("reports an empty reply when a side call answers with thinking only twice on the warm process", async () => {
    const h = harness([
      INIT,
      AUTH,
      NEW,
      THINK_ONLY,
      CLOSE,
      newSession("s2"),
      { expect: "session/prompt", notify: [chunk("hmm", "agent_thought_chunk", "s2")], reply: END },
      CLOSE,
    ]);
    const parts = await run(h, opts([system("Summarize"), user("hello")], sideHeaders("compaction")));
    const errors = errorsOf(parts);
    expect(errors).toHaveLength(1);
    expect(at(errors).error).toMatchObject({ code: "empty_reply" });
    expect(maybeFinish(parts)).toBeUndefined();
    expect(h.starts()).toHaveLength(1);
    expect(h.recv("session/new")).toHaveLength(2);
    expect(h.recv("session/close")).toHaveLength(2);
  });

  it("side-call thinking-only retry via doGenerate uses distinct part ids on the same warm process", async () => {
    const h = harness([INIT, AUTH, NEW, THINK_ONLY, CLOSE, newSession("s2"), promptReply("Title", "s2"), CLOSE]);
    let streamed!: Promise<LanguageModelV3StreamPart[]>;
    const origDoStream = h.model.doStream.bind(h.model);
    vi.spyOn(h.model, "doStream").mockImplementation(async (opt) => {
      const { stream } = await origDoStream(opt);
      const [copy, forGenerate] = stream.tee();
      streamed = collect(copy);
      return { stream: forGenerate };
    });

    const res = await h.model.doGenerate(opts([system("Generate a title"), user("hello")], sideHeaders("title")));
    const parts = await streamed;
    const startIds = parts.filter((p) => p.type === "reasoning-start" || p.type === "text-start").map((p) => p.id);

    expect(startIds).toEqual(["reasoning-0", "r1-text-0"]);
    expect(res.content).toEqual([
      { type: "reasoning", text: "hmm" },
      { type: "text", text: "Title" },
    ]);
    expect(res.finishReason.unified).toBe("stop");
    expect(h.starts()).toHaveLength(1);
    expect(h.recv("session/new")).toHaveLength(2);
    expect(h.recv("session/close")).toHaveLength(2);
  });

  it("aborting a side call between retries errors without opening a second session or process", async () => {
    const ac = new AbortController();
    const log = vi.fn((_level: "info" | "warn" | "error", msg: string) => {
      if (msg.includes("retrying once")) ac.abort(new Error("stop retry"));
    });
    const h = harness([INIT, AUTH, NEW, THINK_ONLY, CLOSE], { deps: { log } });
    const parts = await run(
      h,
      opts([system("Generate a title"), user("hello")], { ...sideHeaders("title"), abortSignal: ac.signal }),
    );
    expect(errorsOf(parts).map((e) => e.error.message)).toEqual(["stop retry"]);
    expect(maybeFinish(parts)).toBeUndefined();
    expect(h.starts()).toHaveLength(1);
    expect(h.recv("session/new")).toHaveLength(1);
    expect(h.recv("session/close")).toHaveLength(1);
  });
});
