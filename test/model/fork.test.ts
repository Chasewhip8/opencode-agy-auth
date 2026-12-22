import { Effect } from "effect";
import { describe, expect, it } from "vitest";
import { AGY_SIDE_SPAWN_ARGS, FORK_HEADER, SIDE_POOL_KEY } from "../../packages/opencode/constants";
import { COMPACTION_SYSTEM_TEXT, SIDE_CALL_SYSTEM_TEXT } from "../../packages/opencode/model/side";
import { tempDir } from "../fixtures/temp-dir";
import {
  AUTH,
  assistant,
  at,
  CLOSE,
  chunk,
  END,
  errorsOf,
  harness,
  INIT,
  NEW,
  newSession,
  opts,
  paramsOf,
  promptReply,
  readUntilText,
  run,
  savedRecord,
  sharedSessions,
  sideHeaders,
  system,
  textOf,
  user,
} from "./harness";

const INIT_FORK = {
  expect: "initialize",
  reply: { protocolVersion: 1, agentCapabilities: { sessionCapabilities: { fork: {} } } },
};

describe("AgyLanguageModel session/fork for OpenCode forked sessions", () => {
  it("forks the parent agy session on a tip fork and sends only the delta message", async () => {
    const h = harness({
      runs: [
        [INIT_FORK, AUTH, newSession("s-parent"), promptReply("a1", "s-parent")],
        [
          INIT_FORK,
          AUTH,
          { expect: "session/fork", reply: { sessionId: "s-child", models: NEW.reply.models } },
          promptReply("a2", "s-child"),
          promptReply("a3", "s-child"),
        ],
      ],
    });

    const p1 = await run(h, opts([system("SYS"), user("u1")], {}, "ses-parent"));
    expect(textOf(p1)).toBe("a1");

    const c1 = await run(
      h,
      opts([system("SYS"), user("u1"), assistant("a1"), user("u2")], {
        headers: { "X-OpenCode-Session-Id": "ses-child", [FORK_HEADER]: "ses-parent" },
      }),
    );
    expect(errorsOf(c1)).toHaveLength(0);
    expect(textOf(c1)).toBe("a2");
    expect(h.recv("session/fork")).toHaveLength(1);
    expect(paramsOf(h, "session/fork").sessionId).toBe("s-parent");
    expect(h.recv("session/new")).toHaveLength(1);
    const childPrompt1 = paramsOf(h, "session/prompt", 1);
    expect(childPrompt1).toEqual({ sessionId: "s-child", prompt: [{ type: "text", text: "u2" }] });
    expect((await savedRecord(h, "ses-child")).agySessionId).toBe("s-child");

    const c2 = await run(
      h,
      opts([system("SYS"), user("u1"), assistant("a1"), user("u2"), assistant("a2"), user("u3")], {
        headers: { "X-OpenCode-Session-Id": "ses-child", [FORK_HEADER]: "ses-parent" },
      }),
    );
    expect(textOf(c2)).toBe("a3");
    expect(h.recv("session/fork")).toHaveLength(1);
    expect(paramsOf(h, "session/prompt", 2)).toEqual({
      sessionId: "s-child",
      prompt: [{ type: "text", text: "u3" }],
    });
  });

  it("skips session/fork on a mid-conversation fork and replays only the kept branch", async () => {
    const h = harness({
      runs: [
        [INIT_FORK, AUTH, newSession("s-parent"), promptReply("a1", "s-parent"), promptReply("a2", "s-parent")],
        [INIT_FORK, AUTH, newSession("s-branch"), promptReply("b2", "s-branch")],
      ],
    });

    await run(h, opts([system("SYS"), user("u1")], {}, "ses-parent"));
    await run(h, opts([system("SYS"), user("u1"), assistant("a1"), user("u2")], {}, "ses-parent"));

    const branch = await run(
      h,
      opts([system("SYS"), user("u1"), assistant("a1"), user("branch-q")], {
        headers: { "X-OpenCode-Session-Id": "ses-branch", [FORK_HEADER]: "ses-parent" },
      }),
    );
    expect(errorsOf(branch)).toHaveLength(0);
    expect(textOf(branch)).toBe("b2");
    expect(h.recv("session/fork")).toHaveLength(0);
    expect(h.recv("session/new")).toHaveLength(2);
    const branchPrompt = paramsOf(h, "session/prompt", 2).prompt;
    expect(at(branchPrompt).text).toContain("<conversation-checkpoint>");
    expect(at(branchPrompt).text).toContain("u1");
    expect(at(branchPrompt).text).not.toContain("u2");
    expect(branchPrompt[1]).toEqual({ type: "text", text: "branch-q" });
  });

  it("falls back to session/new with full checkpoint replay when session/fork fails or is unsupported", async () => {
    const h1 = harness({
      runs: [
        [INIT_FORK, AUTH, newSession("s-parent"), promptReply("a1", "s-parent")],
        [
          INIT_FORK,
          AUTH,
          { expect: "session/fork", error: { code: -32002, message: "session not found" } },
          newSession("s-fallback"),
          promptReply("a2", "s-fallback"),
        ],
      ],
    });
    await run(h1, opts([system("SYS"), user("u1")], {}, "ses-parent"));
    const c1 = await run(
      h1,
      opts([system("SYS"), user("u1"), assistant("a1"), user("u2")], {
        headers: { "X-OpenCode-Session-Id": "ses-child", [FORK_HEADER]: "ses-parent" },
      }),
    );
    expect(errorsOf(c1)).toHaveLength(0);
    expect(textOf(c1)).toBe("a2");
    expect(h1.recv("session/fork")).toHaveLength(1);
    expect(h1.recv("session/new")).toHaveLength(2);
    expect(at(paramsOf(h1, "session/prompt", 1).prompt).text).toContain("<conversation-checkpoint>");
    expect(h1.deps.log).toHaveBeenCalledWith("warn", expect.stringContaining("session/fork failed"));

    const h2 = harness({
      runs: [
        [INIT, AUTH, newSession("s-parent"), promptReply("a1", "s-parent")],
        [INIT, AUTH, newSession("s-old"), promptReply("a2", "s-old")],
      ],
    });
    await run(h2, opts([system("SYS"), user("u1")], {}, "ses-parent"));
    const c2 = await run(
      h2,
      opts([system("SYS"), user("u1"), assistant("a1"), user("u2")], {
        headers: { "X-OpenCode-Session-Id": "ses-child", [FORK_HEADER]: "ses-parent" },
      }),
    );
    expect(errorsOf(c2)).toHaveLength(0);
    expect(textOf(c2)).toBe("a2");
    expect(h2.recv("session/fork")).toHaveLength(0);
    expect(at(paramsOf(h2, "session/prompt", 1).prompt).text).toContain("<conversation-checkpoint>");
  });

  it("skips session/fork when parent fingerprint differs or parent has an in-flight turn", async () => {
    const h1 = harness({
      runs: [
        [INIT_FORK, AUTH, newSession("s-parent"), promptReply("a1", "s-parent")],
        [INIT_FORK, AUTH, newSession("s-child"), promptReply("a2", "s-child")],
      ],
    });
    await run(h1, opts([system("SYS-A"), user("u1")], {}, "ses-parent"));
    const c1 = await run(
      h1,
      opts([system("SYS-B"), user("u1"), assistant("a1"), user("u2")], {
        headers: { "X-OpenCode-Session-Id": "ses-child", [FORK_HEADER]: "ses-parent" },
      }),
    );
    expect(textOf(c1)).toBe("a2");
    expect(h1.recv("session/fork")).toHaveLength(0);

    const { pool, store } = sharedSessions();
    const parent = harness(
      [
        INIT_FORK,
        AUTH,
        newSession("s-parent"),
        promptReply("a1", "s-parent"),
        { expect: "session/prompt", notify: [chunk("streaming", "agent_message_chunk", "s-parent")] },
      ],
      { pool, store },
    );
    const child = harness([INIT_FORK, AUTH, newSession("s-child"), promptReply("child-ok", "s-child")], {
      pool,
      store,
      deps: { cwd: parent.dir },
    });
    await run(parent, opts([system("SYS"), user("u1")], {}, "ses-parent"));
    const ac = new AbortController();
    const { stream } = await parent.model.doStream(
      opts([system("SYS"), user("u1"), assistant("a1"), user("busy")], { abortSignal: ac.signal }, "ses-parent"),
    );
    const reader = stream.getReader();
    await readUntilText(reader);
    const c2 = await run(
      child,
      opts([system("SYS"), user("u1"), assistant("a1"), user("u2")], {
        headers: { "X-OpenCode-Session-Id": "ses-child", [FORK_HEADER]: "ses-parent" },
      }),
    );
    expect(textOf(c2)).toBe("child-ok");
    expect(child.recv("session/fork")).toHaveLength(0);
    ac.abort(new Error("stop"));
    for (;;) {
      const { done } = await reader.read();
      if (done) break;
    }
  });
});

describe("AgyLanguageModel session/fork for compaction and generate side calls", () => {
  it("forks primary session on opencode-side for compaction and reuses the warm process for generate", async () => {
    const worktree = tempDir("agy-side-wt-");
    const h = harness(
      {
        runs: [
          [INIT_FORK, AUTH, newSession("s-primary"), promptReply("a1", "s-primary")],
          [
            INIT_FORK,
            AUTH,
            { expect: "session/fork", reply: { sessionId: "s-compact", models: NEW.reply.models } },
            promptReply("## Objective\nDone", "s-compact"),
            CLOSE,
            { expect: "session/fork", reply: { sessionId: "s-gen", models: NEW.reply.models } },
            promptReply("Status OK", "s-gen"),
            CLOSE,
          ],
        ],
      },
      { deps: { resolveCwd: () => Effect.succeed(worktree) } },
    );

    await run(h, opts([system("Primary sys"), user("u1")], {}, "ses-1"));
    const beforeStore = await savedRecord(h);

    const compact = await run(
      h,
      opts(
        [system("Primary sys"), user("u1"), assistant("a1"), user("Compact using template")],
        sideHeaders("compaction"),
      ),
    );
    expect(errorsOf(compact)).toHaveLength(0);
    expect(textOf(compact)).toBe("## Objective\nDone");
    expect(h.starts()).toHaveLength(2);
    expect(at(h.starts(), 1).argv).toEqual([...AGY_SIDE_SPAWN_ARGS]);
    expect(h.deps.pool.get(SIDE_POOL_KEY)?.bridge).toBeUndefined();
    expect(paramsOf(h, "session/fork")).toEqual({
      sessionId: "s-primary",
      cwd: worktree,
      mcpServers: [],
      _meta: {
        antigravity: {
          systemPrompt: { append: `${COMPACTION_SYSTEM_TEXT}\n\n${SIDE_CALL_SYSTEM_TEXT}` },
        },
      },
    });
    expect(paramsOf(h, "session/prompt", 1)).toEqual({
      sessionId: "s-compact",
      prompt: [{ type: "text", text: "Compact using template" }],
    });
    expect(paramsOf(h, "session/close")).toEqual({ sessionId: "s-compact" });
    expect(await savedRecord(h)).toEqual(beforeStore);

    const gen = await run(
      h,
      opts([system("Gen sys"), user("u1"), assistant("a1"), user("Summarize status")], sideHeaders("generate")),
    );
    expect(errorsOf(gen)).toHaveLength(0);
    expect(textOf(gen)).toBe("Status OK");
    expect(h.starts()).toHaveLength(2);
    expect(h.recv("session/fork")).toHaveLength(2);
    expect(paramsOf(h, "session/fork", 1)._meta.antigravity.systemPrompt.append).toBe(
      `Gen sys\n\n${SIDE_CALL_SYSTEM_TEXT}`,
    );
    expect(paramsOf(h, "session/prompt", 2)).toEqual({
      sessionId: "s-gen",
      prompt: [{ type: "text", text: "Summarize status" }],
    });
    expect(h.recv("session/close").map((e) => e.message.params.sessionId)).toEqual(["s-compact", "s-gen"]);
    expect(await savedRecord(h)).toEqual(beforeStore);
  });

  it("falls back to session/new with full checkpoint when compaction session/fork fails, and skips re-forking on retry", async () => {
    const h = harness({
      runs: [
        [INIT_FORK, AUTH, newSession("s-primary"), promptReply("a1", "s-primary")],
        [
          INIT_FORK,
          AUTH,
          { expect: "session/fork", error: { code: -32002, message: "session not found" } },
          newSession("s-fb-1"),
          { expect: "session/prompt", notify: [chunk("thinking...", "agent_thought_chunk", "s-fb-1")], reply: END },
          CLOSE,
          newSession("s-fb-2"),
          promptReply("Summary", "s-fb-2"),
          CLOSE,
        ],
      ],
    });

    await run(h, opts([system("SYS"), user("u1")], {}, "ses-1"));
    const compact = await run(
      h,
      opts([system("SYS"), user("u1"), assistant("a1"), user("Compact now")], sideHeaders("compaction")),
    );
    expect(errorsOf(compact)).toHaveLength(0);
    expect(textOf(compact)).toBe("Summary");
    expect(h.recv("session/fork")).toHaveLength(1);
    expect(h.recv("session/new")).toHaveLength(3);
    expect(at(paramsOf(h, "session/prompt", 1).prompt).text).toContain("<conversation-checkpoint>");
    expect(at(paramsOf(h, "session/prompt", 2).prompt).text).toContain("<conversation-checkpoint>");
    expect(h.recv("session/close").map((e) => e.message.params.sessionId)).toEqual(["s-fb-1", "s-fb-2"]);
  });

  it("retries a thinking-only forked compaction by re-forking on the warm side process", async () => {
    const h = harness({
      runs: [
        [INIT_FORK, AUTH, newSession("s-primary"), promptReply("a1", "s-primary")],
        [
          INIT_FORK,
          AUTH,
          { expect: "session/fork", reply: { sessionId: "s-f1", models: NEW.reply.models } },
          { expect: "session/prompt", notify: [chunk("hmm", "agent_thought_chunk", "s-f1")], reply: END },
          CLOSE,
          { expect: "session/fork", reply: { sessionId: "s-f2", models: NEW.reply.models } },
          promptReply("Compacted", "s-f2"),
          CLOSE,
        ],
      ],
    });

    await run(h, opts([system("SYS"), user("u1")], {}, "ses-1"));
    const compact = await run(
      h,
      opts([system("SYS"), user("u1"), assistant("a1"), user("Compact now")], sideHeaders("compaction")),
    );
    expect(errorsOf(compact)).toHaveLength(0);
    expect(textOf(compact)).toBe("Compacted");
    expect(h.recv("session/fork")).toHaveLength(2);
    expect(paramsOf(h, "session/prompt", 1)).toEqual({
      sessionId: "s-f1",
      prompt: [{ type: "text", text: "Compact now" }],
    });
    expect(paramsOf(h, "session/prompt", 2)).toEqual({
      sessionId: "s-f2",
      prompt: [{ type: "text", text: "Compact now" }],
    });
    expect(h.recv("session/close").map((e) => e.message.params.sessionId)).toEqual(["s-f1", "s-f2"]);
  });

  it("skips session/fork for title calls, unrelated generate prompts, mutated history, or auth mismatch", async () => {
    let authIdentity = "acct-1";
    const h = harness(
      {
        runs: [
          [INIT_FORK, AUTH, newSession("s-primary"), promptReply("a1", "s-primary")],
          [
            INIT_FORK,
            AUTH,
            newSession("s-title"),
            promptReply("Title", "s-title"),
            CLOSE,
            newSession("s-standalone"),
            promptReply("Standalone", "s-standalone"),
            CLOSE,
            newSession("s-pruned"),
            promptReply("Pruned", "s-pruned"),
            CLOSE,
          ],
          [INIT_FORK, AUTH, newSession("s-auth2"), promptReply("Auth2", "s-auth2"), CLOSE],
        ],
      },
      { deps: { auth: () => Effect.succeed({ method: "oauth-personal", identity: authIdentity }) } },
    );

    await run(h, opts([system("SYS"), user("u1")], {}, "ses-1"));
    expect(
      textOf(await run(h, opts([system("Title"), user("u1"), assistant("a1"), user("Name it")], sideHeaders("title")))),
    ).toBe("Title");
    expect(textOf(await run(h, opts([system("Gen"), user("unrelated")], sideHeaders("generate"))))).toBe("Standalone");
    expect(
      textOf(
        await run(
          h,
          opts([system("SYS"), user("u1-pruned"), assistant("a1"), user("Compact")], sideHeaders("compaction")),
        ),
      ),
    ).toBe("Pruned");

    authIdentity = "acct-2";
    expect(
      textOf(
        await run(h, opts([system("SYS"), user("u1"), assistant("a1"), user("Compact")], sideHeaders("compaction"))),
      ),
    ).toBe("Auth2");
    expect(h.recv("session/fork")).toHaveLength(0);
  });

  it("respawns a dead warm side process when session/fork hits a closed pipe", async () => {
    const h = harness({
      runs: [
        [INIT_FORK, AUTH, newSession("s-primary"), promptReply("a1", "s-primary")],
        [
          INIT_FORK,
          AUTH,
          newSession("s-title"),
          promptReply("T", "s-title"),
          CLOSE,
          { expect: "session/fork", exit: 1 },
        ],
        [
          INIT_FORK,
          AUTH,
          { expect: "session/fork", reply: { sessionId: "s-compact", models: NEW.reply.models } },
          promptReply("Recovered", "s-compact"),
          CLOSE,
        ],
      ],
    });

    await run(h, opts([system("SYS"), user("u1")], {}, "ses-1"));
    await run(h, opts([system("Title"), user("u1")], sideHeaders("title")));
    const compact = await run(
      h,
      opts([system("SYS"), user("u1"), assistant("a1"), user("Compact now")], sideHeaders("compaction")),
    );
    expect(errorsOf(compact)).toHaveLength(0);
    expect(textOf(compact)).toBe("Recovered");
    expect(h.starts()).toHaveLength(3);
    expect(h.recv("session/fork")).toHaveLength(2);
    expect(paramsOf(h, "session/prompt", 2)).toEqual({
      sessionId: "s-compact",
      prompt: [{ type: "text", text: "Compact now" }],
    });
  });
});
