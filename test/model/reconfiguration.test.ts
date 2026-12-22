import { realpathSync } from "node:fs";
import { type LanguageModelV3FunctionTool, type LanguageModelV3Message } from "@ai-sdk/provider";
import { Effect, Latch } from "effect";
import { describe, expect, it, onTestFinished, vi } from "vitest";
import { AGY_ACP_PROVIDER_ID, TOOL_REMOVED_TEXT } from "../../packages/opencode/constants";
import { tempDir } from "../fixtures/temp-dir";
import {
  AUTH,
  assistant,
  assistantCall,
  at,
  bridgeTexts,
  chunk,
  collect,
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
  promptReply,
  promptTexts,
  READ_TOOL,
  readCall,
  run,
  savedRecord,
  system,
  textDeltas,
  toolResult,
  trackClaims,
  user,
} from "./harness";

const WRITE_TOOL: LanguageModelV3FunctionTool = {
  type: "function",
  name: "write",
  description: "Write a file",
  inputSchema: { type: "object", properties: { path: { type: "string" } }, required: ["path"] },
};

function readThenRestart(firstReply: string, nextReply: string) {
  return {
    runs: [
      [
        INIT,
        AUTH,
        NEW,
        { expect: "session/prompt", callMcp: readCall("t1", "a"), notifyAfter: [chunk(firstReply)], reply: END },
      ],
      [INIT, AUTH, newSession("s2"), promptReply(nextReply, "s2")],
    ],
  };
}

describe("AgyLanguageModel fingerprint changes and tool availability", () => {
  it("replaces the live session when the fingerprint changes", async () => {
    const h = harness({
      runs: [
        [INIT, AUTH, NEW, PROMPT_OK],
        [INIT, AUTH, newSession("s2"), PROMPT_OK],
      ],
    });
    await run(h, opts([system("v1"), user("hi")]));
    await run(h, opts([system("v2"), user("hi"), assistant("yo"), user("more")]));
    expect(h.starts()).toHaveLength(2);
    const prompts = promptTexts(h);
    expect(prompts[1]![0]).toContain("<conversation-checkpoint>");
    expect(prompts[1]![1]).toBe("more");
    expect((await savedRecord(h)).agySessionId).toBe("s2");
  });

  it("finishes parked tool turn before respawning when system prompt or tools change mid-turn", async () => {
    const waitForClaims = trackClaims();
    const h1 = harness(readThenRestart("done-1", "done-2"));

    const p1 = await run(h1, opts([system("sys-v1"), user("read a")], { tools: [READ_TOOL] }));
    expect(finishOf(p1).finishReason.unified).toBe("tool-calls");
    const live1 = h1.deps.pool.get("ses-1")!;
    await waitForClaims(live1);
    const disposeSpy1 = vi.spyOn(live1, "dispose");

    const p2 = await run(
      h1,
      opts([system("sys-v2"), user("read a"), assistantCall("t1", { path: "a" }), toolResult("t1", "file A")], {
        tools: [READ_TOOL],
      }),
    );
    expect(disposeSpy1).not.toHaveBeenCalled();
    expect(h1.starts()).toHaveLength(1);
    expect(bridgeTexts(h1)).toEqual(["file A"]);
    expect(finishOf(p2).finishReason.unified).toBe("stop");
    expect(textDeltas(p2)).toEqual(["done-1"]);

    const p3 = await run(
      h1,
      opts(
        [
          system("sys-v2"),
          user("read a"),
          assistantCall("t1", { path: "a" }),
          toolResult("t1", "file A"),
          assistant("done-1"),
          user("next"),
        ],
        { tools: [READ_TOOL] },
      ),
    );
    expect(disposeSpy1).toHaveBeenCalledTimes(1);
    expect(h1.starts()).toHaveLength(2);
    expect(paramsOf(h1, "session/new", 1)._meta.antigravity.systemPrompt.append).toContain("sys-v2");
    expect(textDeltas(p3)).toEqual(["done-2"]);
    expect((await savedRecord(h1)).agySessionId).toBe("s2");

    const h2 = harness({
      runs: [
        [
          INIT,
          AUTH,
          NEW,
          {
            expect: "session/prompt",
            rounds: [
              { callMcp: readCall("t1", "a") },
              { callMcp: { tool: "write", args: { path: "b" }, toolCallId: "t2" }, notifyAfter: [chunk("fallback")] },
            ],
            reply: END,
          },
        ],
        [INIT, AUTH, newSession("s2"), promptReply("after-respawn", "s2")],
      ],
    });

    const t1Step = await run(h2, opts([user("edit b")], { tools: [READ_TOOL, WRITE_TOOL] }));
    expect(finishOf(t1Step).finishReason.unified).toBe("tool-calls");
    const live2 = h2.deps.pool.get("ses-1")!;
    await waitForClaims(live2);
    const disposeSpy2 = vi.spyOn(live2, "dispose");

    await run(
      h2,
      opts([user("edit b"), assistantCall("t1", { path: "a" }), toolResult("t1", "file A")], {
        tools: [READ_TOOL],
      }),
    );
    if (live2.turn) await Effect.runPromise(live2.turn.done);
    expect(disposeSpy2).not.toHaveBeenCalled();
    expect(h2.starts()).toHaveLength(1);
    expect(bridgeTexts(h2)).toEqual(["file A", TOOL_REMOVED_TEXT]);

    const h3 = harness(readThenRestart("finished", "fresh"));
    const s1 = await run(h3, opts([user("read a")], { tools: [READ_TOOL, WRITE_TOOL] }));
    expect(finishOf(s1).finishReason.unified).toBe("tool-calls");
    const live3 = h3.deps.pool.get("ses-1")!;
    await waitForClaims(live3);
    const disposeSpy3 = vi.spyOn(live3, "dispose");

    const s2 = await run(
      h3,
      opts([user("read a"), assistantCall("t1", { path: "a" }), toolResult("t1", "file A")], { tools: [READ_TOOL] }),
    );
    expect(disposeSpy3).not.toHaveBeenCalled();
    expect(h3.starts()).toHaveLength(1);
    expect(finishOf(s2).finishReason.unified).toBe("stop");
    expect(textDeltas(s2)).toEqual(["finished"]);

    const s3 = await run(
      h3,
      opts(
        [
          user("read a"),
          assistantCall("t1", { path: "a" }),
          toolResult("t1", "file A"),
          assistant("finished"),
          user("next"),
        ],
        { tools: [READ_TOOL] },
      ),
    );
    expect(disposeSpy3).toHaveBeenCalledTimes(1);
    expect(h3.starts()).toHaveLength(2);
    expect(paramsOf(h3, "session/new", 1)._meta.antigravity.systemPrompt.append).not.toContain("Write a file");
    expect(textDeltas(s3)).toEqual(["fresh"]);
  });

  it("stops parked turn immediately when step offers zero tools even if parked", async () => {
    const waitForClaims = trackClaims();
    const h = harness(readThenRestart("should-not-run", "no-tools-reply"));

    const first = await run(h, opts([user("read a")], { tools: [READ_TOOL] }));
    expect(finishOf(first).finishReason.unified).toBe("tool-calls");
    const live1 = h.deps.pool.get("ses-1")!;
    await waitForClaims(live1);
    const disposeSpy = vi.spyOn(live1, "dispose");

    const second = await run(
      h,
      opts([user("read a"), assistantCall("t1", { path: "a" }), toolResult("t1", "file A")], { tools: [] }),
    );
    expect(disposeSpy).toHaveBeenCalledTimes(1);
    expect(h.starts()).toHaveLength(2);
    expect(finishOf(second).finishReason.unified).toBe("stop");
    expect(textDeltas(second)).toEqual(["no-tools-reply"]);
    expect(promptTexts(h)[1]![0]).toContain("file A");
  });

  it("strips tools and tool index when toolChoice.type is none", async () => {
    const h = harness([INIT, AUTH, NEW, PROMPT_OK]);
    const parts = await run(
      h,
      opts([system("You are helpful"), user("wrap up")], {
        tools: [READ_TOOL],
        toolChoice: { type: "none" },
      }),
    );
    expect(errorsOf(parts)).toHaveLength(0);
    expect(finishOf(parts).finishReason.unified).toBe("stop");
    const append = paramsOf(h, "session/new")._meta.antigravity.systemPrompt.append;
    expect(append).toBe("You are helpful");
    expect(append).not.toContain("Available tools");
    const lists = h.bridge("tools/list");
    expect(lists).toHaveLength(1);
    expect(at(lists).response.result.tools).toEqual([]);
  });

  it("stops parked turn immediately when toolChoice.type is none", async () => {
    const waitForClaims = trackClaims();
    const h = harness(readThenRestart("should-not-run", "wrap-up-reply"));

    const first = await run(h, opts([user("read a")], { tools: [READ_TOOL] }));
    expect(finishOf(first).finishReason.unified).toBe("tool-calls");
    const live1 = h.deps.pool.get("ses-1")!;
    await waitForClaims(live1);
    const disposeSpy = vi.spyOn(live1, "dispose");

    const second = await run(
      h,
      opts([user("read a"), assistantCall("t1", { path: "a" }), toolResult("t1", "file A")], {
        tools: [READ_TOOL],
        toolChoice: { type: "none" },
      }),
    );
    expect(disposeSpy).toHaveBeenCalledTimes(1);
    expect(h.starts()).toHaveLength(2);
    expect(finishOf(second).finishReason.unified).toBe("stop");
    expect(textDeltas(second)).toEqual(["wrap-up-reply"]);
    const lists = h.bridge("tools/list");
    expect(lists).toHaveLength(2);
    expect(at(lists, 1).response.result.tools).toEqual([]);
  });

  it("does not defer restart when auth or cwd changes mid-turn", async () => {
    const waitForClaims = trackClaims();

    let currentAuth = { method: "gemini-api-key" as const, apiKey: "k1", identity: "id-1" };
    const hAuth = harness(readThenRestart("old-auth", "new-auth"), {
      deps: { auth: () => Effect.succeed(currentAuth) },
    });

    const a1 = await run(hAuth, opts([user("read a")], { tools: [READ_TOOL] }));
    expect(finishOf(a1).finishReason.unified).toBe("tool-calls");
    const liveAuth = hAuth.deps.pool.get("ses-1")!;
    await waitForClaims(liveAuth);
    const disposeAuth = vi.spyOn(liveAuth, "dispose");

    currentAuth = { method: "gemini-api-key" as const, apiKey: "k2", identity: "id-2" };
    const a2 = await run(
      hAuth,
      opts([user("read a"), assistantCall("t1", { path: "a" }), toolResult("t1", "file A")], { tools: [READ_TOOL] }),
    );
    expect(disposeAuth).toHaveBeenCalledTimes(1);
    expect(hAuth.starts()).toHaveLength(2);
    expect(textDeltas(a2)).toEqual(["new-auth"]);

    const dir1 = tempDir("agy-cwd-1-");
    const dir2 = tempDir("agy-cwd-2-");
    let currentCwd = dir1;
    const hCwd = harness(readThenRestart("old-cwd", "new-cwd"), {
      deps: { resolveCwd: () => Effect.succeed(currentCwd) },
    });

    const c1 = await run(hCwd, opts([user("read a")], { tools: [READ_TOOL] }));
    expect(finishOf(c1).finishReason.unified).toBe("tool-calls");
    const liveCwd = hCwd.deps.pool.get("ses-1")!;
    await waitForClaims(liveCwd);
    const disposeCwd = vi.spyOn(liveCwd, "dispose");

    currentCwd = dir2;
    const c2 = await run(
      hCwd,
      opts([user("read a"), assistantCall("t1", { path: "a" }), toolResult("t1", "file A")], { tools: [READ_TOOL] }),
    );
    expect(disposeCwd).toHaveBeenCalledTimes(1);
    expect(hCwd.starts()).toHaveLength(2);
    expect(at(hCwd.starts(), 1).cwd).toBe(realpathSync(dir2));
    expect(textDeltas(c2)).toEqual(["new-cwd"]);
  });

  it("does not defer restart when toolAborted is true alongside a fingerprint change", async () => {
    const waitForClaims = trackClaims();
    const h = harness(readThenRestart("should-not-run", "after-abort-respawn"));

    const first = await run(h, opts([system("sys-v1"), user("read a")], { tools: [READ_TOOL] }));
    expect(finishOf(first).finishReason.unified).toBe("tool-calls");
    const live1 = h.deps.pool.get("ses-1")!;
    await waitForClaims(live1);
    const disposeSpy = vi.spyOn(live1, "dispose");

    const abortedResult: LanguageModelV3Message = {
      role: "tool",
      content: [
        {
          type: "tool-result",
          toolCallId: "t1",
          toolName: "read",
          output: { type: "text", value: "Tool execution aborted" },
          providerOptions: { [AGY_ACP_PROVIDER_ID]: { toolError: true, toolAborted: true } },
        },
      ],
    };
    const second = await run(
      h,
      opts([system("sys-v2"), user("read a"), assistantCall("t1", { path: "a" }), abortedResult], {
        tools: [READ_TOOL],
      }),
    );
    expect(disposeSpy).toHaveBeenCalledTimes(1);
    expect(h.starts()).toHaveLength(2);
    expect(textDeltas(second)).toEqual(["after-abort-respawn"]);
  });

  it("restores activeTools when fingerprint reverts to the pooled process after a deferred turn", async () => {
    const waitForClaims = trackClaims();
    const h = harness([
      INIT,
      AUTH,
      NEW,
      {
        expect: "session/prompt",
        callMcp: readCall("t1", "a"),
        notifyAfter: [chunk("done-1")],
        reply: END,
      },
      {
        expect: "session/prompt",
        callMcp: { tool: "write", args: { path: "b" }, toolCallId: "t2" },
        notifyAfter: [chunk("done-2")],
        reply: END,
      },
    ]);

    const step1 = await run(h, opts([user("read a")], { tools: [READ_TOOL, WRITE_TOOL] }));
    expect(finishOf(step1).finishReason.unified).toBe("tool-calls");
    const live1 = h.deps.pool.get("ses-1")!;
    await waitForClaims(live1);

    const step2 = await run(
      h,
      opts([user("read a"), assistantCall("t1", { path: "a" }), toolResult("t1", "file A")], { tools: [READ_TOOL] }),
    );
    expect(finishOf(step2).finishReason.unified).toBe("stop");
    expect(h.starts()).toHaveLength(1);

    const baseHistory: LanguageModelV3Message[] = [
      user("read a"),
      assistantCall("t1", { path: "a" }),
      toolResult("t1", "file A"),
      assistant("done-1"),
      user("now write b"),
    ];
    const step3 = await run(h, opts(baseHistory, { tools: [READ_TOOL, WRITE_TOOL] }));
    expect(finishOf(step3).finishReason.unified).toBe("tool-calls");
    await waitForClaims(live1, 2);

    const step4 = await run(
      h,
      opts([...baseHistory, assistantCall("t2", { path: "b" }, "write"), toolResult("t2", "wrote B", "write")], {
        tools: [READ_TOOL, WRITE_TOOL],
      }),
    );
    expect(h.starts()).toHaveLength(1);
    expect(bridgeTexts(h)).toEqual(["file A", "wrote B"]);
    expect(finishOf(step4).finishReason.unified).toBe("stop");
    expect(textDeltas(step4)).toEqual(["done-2"]);
  });

  it("sets live.busy while driving both normal and deferred parked-turn paths and guards abort before mutating parked", async () => {
    const waitForClaims = trackClaims();
    const h = harness([
      INIT,
      AUTH,
      NEW,
      {
        expect: "session/prompt",
        callMcp: readCall("t1", "a"),
        notifyAfter: [chunk("done-1")],
        reply: END,
      },
    ]);

    // In-memory storage can finish before the reader observes the first part.
    const commit = Latch.makeUnsafe();
    onTestFinished(() => {
      commit.openUnsafe();
    });
    const save = h.deps.store.set.bind(h.deps.store);
    h.deps.store.set = (id, record) => Effect.andThen(commit.await, save(id, record));

    const { stream } = await h.model.doStream(opts([system("SYS-1"), user("read a")], { tools: [READ_TOOL] }));
    let sawBusyDuringStream = false;
    const step1 = await collect(stream, (value) => {
      if (value.type === "tool-call") {
        sawBusyDuringStream = h.deps.pool.get("ses-1")?.busy === true;
        commit.openUnsafe();
      }
    });
    expect(sawBusyDuringStream).toBe(true);
    expect(finishOf(step1).finishReason.unified).toBe("tool-calls");
    const live = h.deps.pool.get("ses-1")!;
    expect(live.busy).toBe(false);
    await waitForClaims(live);

    const ac = new AbortController();
    const origAuth = h.deps.auth;
    const setActiveSpy = vi.spyOn(live.bridge!, "setActiveTools");
    h.deps.auth = () => Effect.tap(origAuth(), () => Effect.sync(() => ac.abort(new Error("aborted before parked"))));
    const abortedParts = await run(
      h,
      opts([system("SYS-2"), user("read a"), assistantCall("t1", { path: "a" }), toolResult("t1", "file A")], {
        tools: [READ_TOOL],
        abortSignal: ac.signal,
      }),
    );
    expect(abortedParts.find((p) => p.type === "error")).toBeDefined();
    expect(setActiveSpy).not.toHaveBeenCalled();
    expect(live.pending.has("t1")).toBe(true);
    expect(live.busy).toBe(false);
    h.deps.auth = origAuth;

    commit.closeUnsafe();
    const step3Stream = (
      await h.model.doStream(
        opts([system("SYS-2"), user("read a"), assistantCall("t1", { path: "a" }), toolResult("t1", "file A")], {
          tools: [READ_TOOL],
        }),
      )
    ).stream;
    let sawBusyDuringDeferred = false;
    const step3 = await collect(step3Stream, (value) => {
      if (value.type === "text-delta") {
        sawBusyDuringDeferred = live.busy === true;
        commit.openUnsafe();
      }
    });
    expect(sawBusyDuringDeferred).toBe(true);
    expect(finishOf(step3).finishReason.unified).toBe("stop");
    expect(live.busy).toBe(false);
  });
});

describe("AgyLanguageModel working directory", () => {
  it("resolves per-session cwd via resolveCwd for both child process cwd and session/new cwd", async () => {
    const sessionDir = tempDir("agy-lm-cwd-");
    const resolveCwd = vi.fn((id: string) => Effect.succeed(id === "ses-cwd" ? sessionDir : undefined));
    const h = harness([INIT, AUTH, NEW, PROMPT_OK], { deps: { resolveCwd } });

    const parts = await run(h, opts([user("hi")], {}, "ses-cwd"));
    expect(errorsOf(parts)).toEqual([]);
    expect(resolveCwd).toHaveBeenCalledWith("ses-cwd");
    expect(at(h.starts()).cwd).toBe(realpathSync(sessionDir));
    expect(paramsOf(h, "session/new").cwd).toBe(sessionDir);
  });

  it("replaces the live session and checkpoints history when resolveCwd changes for the same session", async () => {
    const dirA = tempDir("agy-lm-move-a-");
    const dirB = tempDir("agy-lm-move-b-");
    let currentDir = dirA;
    const h = harness(
      {
        runs: [
          [INIT, AUTH, NEW, PROMPT_OK],
          [INIT, AUTH, newSession("s2"), promptReply("ok", "s2")],
        ],
      },
      { deps: { resolveCwd: () => Effect.succeed(currentDir) } },
    );

    const first = await run(h, opts([user("first")], {}, "ses-move"));
    expect(errorsOf(first)).toEqual([]);
    expect(h.starts()).toHaveLength(1);
    expect(at(h.starts()).cwd).toBe(realpathSync(dirA));
    expect(paramsOf(h, "session/new").cwd).toBe(dirA);

    currentDir = dirB;
    const second = await run(h, opts([user("first"), assistant("ok"), user("second")], {}, "ses-move"));
    expect(errorsOf(second)).toEqual([]);
    expect(h.starts()).toHaveLength(2);
    expect(at(h.starts(), 1).cwd).toBe(realpathSync(dirB));
    expect(paramsOf(h, "session/new", 1).cwd).toBe(dirB);
    const prompts = promptTexts(h);
    expect(prompts[1]![0]).toContain("<conversation-checkpoint>");
    expect(prompts[1]![1]).toBe("second");
    expect((await savedRecord(h, "ses-move")).agySessionId).toBe("s2");
  });

  it("falls back to deps.cwd when resolveCwd returns empty or rejects", async () => {
    const resolveCwd = vi
      .fn<() => Effect.Effect<string | undefined, Error>>()
      .mockReturnValueOnce(Effect.succeed(""))
      .mockReturnValueOnce(Effect.fail(new Error("lookup failed")));
    const h = harness([INIT, AUTH, NEW, PROMPT_OK], { deps: { resolveCwd } });

    const first = await run(h, opts([user("first")], {}, "ses-fallback-1"));
    expect(errorsOf(first)).toEqual([]);
    expect(at(h.starts()).cwd).toBe(realpathSync(h.dir));
    expect(paramsOf(h, "session/new").cwd).toBe(h.dir);

    const second = await run(h, opts([user("second")], {}, "ses-fallback-2"));
    expect(errorsOf(second)).toEqual([]);
    expect(at(h.starts(), 1).cwd).toBe(realpathSync(h.dir));
    expect(paramsOf(h, "session/new", 1).cwd).toBe(h.dir);
    expect(h.deps.log).toHaveBeenCalledWith("warn", expect.stringContaining("lookup failed"));
  });
});
