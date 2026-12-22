import type { LanguageModelV3Message, LanguageModelV3Prompt } from "@ai-sdk/provider";
import { assert, describe, expect, it } from "vitest";
import { isToolMedia } from "../../packages/opencode/session/messages";
import { hashMessage } from "../../packages/opencode/session/prompt";
import { interruptRecord } from "../../packages/opencode/session/record";
import {
  canResumeSession,
  decideForkDelta,
  decideSync,
  trailingUserStartIndex,
} from "../../packages/opencode/session/sync";
import { asst, rec, sys, toolMsg, user } from "./fixtures";

describe("canResumeSession", () => {
  const hist = [user("q1"), asst("a1")];

  it("matches 1.6.1 canonical hashes only when the original message parts are still present", () => {
    // Fixed outputs of the 1.6.1 hash function (514b4f9), not today's hashMessage.
    const messageHashes = [
      "33d30d630e2c7271b34dd20dd53e3f4a2a74f501e0e3a20e9961c935f8d2e45f",
      "0916350bf9ad5f72e28c7969cbb9c6be4ceafcda376e517a9467bad070d2e116",
    ];
    const submittedHashes = [...messageHashes, "7a1b5e2f7d41c96b7673b63657e7760407ac871691321e565f9e7d9a834a4bc3"];
    const original: LanguageModelV3Prompt = [
      sys,
      user("start"),
      {
        role: "assistant",
        content: [
          { type: "reasoning", text: "thought" },
          { type: "text", text: "fi" },
          { type: "text", text: "nal" },
        ],
      },
    ];
    const next: LanguageModelV3Prompt = [
      ...original,
      {
        role: "user",
        content: [
          { type: "text", text: "go" },
          { type: "text", text: " on" },
        ],
      },
    ];
    const stored = rec([], { messageHashes });
    const interrupted = { ...stored, interrupted: true, submittedHashes };
    expect(canResumeSession(stored, next, "fp")).toBe(true);
    expect(decideSync(stored, next, "fp").kind).toBe("continue");
    expect(decideForkDelta(stored, next)).toEqual([
      { type: "text", text: "go" },
      { type: "text", text: " on" },
    ]);
    expect(canResumeSession(interrupted, next, "fp")).toBe(true);
    expect(decideSync(interrupted, next, "fp").kind).toBe("catch-up");

    const stripped = [sys, user("start"), asst("final"), user("go on")];
    expect(canResumeSession(stored, stripped, "fp")).toBe(false);
    expect(decideSync(stored, stripped, "fp").kind).toBe("changed");
    expect(decideForkDelta(stored, stripped)).toBeUndefined();
    expect(decideSync(interrupted, [...original, user("go on")], "fp").kind).toBe("changed");
  });

  it("replays edited or rewound interrupted turns on both warm and cold sessions", () => {
    const submitted = [...hist, user("discarded B")];
    const record = rec(hist, { interrupted: true, submittedHashes: submitted.map(hashMessage) });
    for (const prompt of [
      [sys, ...hist],
      [sys, ...hist, user("replacement C")],
    ]) {
      expect(canResumeSession(record, prompt, "fp")).toBe(false);
      expect(decideSync(record, prompt, "fp")).toEqual({
        kind: "changed",
        blocks: decideSync(undefined, prompt, "fp").blocks,
      });
    }
    const intact = [sys, ...submitted, asst("partial"), user("continue")];
    expect(canResumeSession(record, intact, "fp")).toBe(true);
    expect(decideSync(record, intact, "fp").kind).toBe("catch-up");
  });

  it("checks submitted input even if the first turn was interrupted before a commit", () => {
    const first = rec([], { interrupted: true, submittedHashes: [hashMessage(user("first"))] });
    expect(decideSync(first, [user("replacement")], "fp").kind).toBe("changed");
  });

  it("retains unsent steering only on the warm process that holds the deferred blocks", () => {
    const record = rec([...hist, user("steer")], { interrupted: true });
    const next = [sys, ...hist, user("steer"), user("follow up")];
    expect(canResumeSession(record, next, "fp")).toBe(false);
    const decision = decideSync(record, next, "fp");
    expect(decision.kind).toBe("catch-up");
    assert(decision.blocks[0]?.type === "text");
    expect(decision.blocks[0].text).toContain("follow up");
    expect(decision.blocks[0].text).not.toContain("steer");
    expect(decideSync(record, [sys, ...hist, user("different")], "fp").kind).toBe("changed");
  });

  it("allows resuming clean, interrupted (matching submittedHashes), and pendingTurn (with deliveredCount) records", () => {
    const next: LanguageModelV3Prompt = [sys, ...hist, user("q2")];
    const submittedHashes = [...hist, user("q2")].map(hashMessage);
    expect(canResumeSession(rec(hist), next, "fp")).toBe(true);
    expect(canResumeSession(rec(hist, { interrupted: true, submittedHashes }), next, "fp")).toBe(true);
    expect(canResumeSession(rec(hist, { pendingTurn: true, deliveredCount: hist.length }), next, "fp")).toBe(true);
  });

  it("allows resuming pendingTurn with deliveredCount < messageHashes.length even when no newer messages were appended", () => {
    const prompt: LanguageModelV3Prompt = [sys, ...hist, user("steer")];
    const r = rec([...hist, user("steer")], { pendingTurn: true, deliveredCount: 2 });
    expect(canResumeSession(r, prompt, "fp")).toBe(true);
    expect(decideSync(r, prompt, "fp", { recoverPendingTurn: true })).toEqual({
      kind: "catch-up",
      blocks: [{ type: "text", text: "steer" }],
    });
  });

  it("never resumes an interrupted turn past input that only existed in the old process", () => {
    const submitted = hist.map(hashMessage);
    const previous = rec([...hist, user("steer")], {
      authKey: "oauth-personal:none",
      pendingTurn: true,
      deliveredCount: hist.length,
    });
    const interrupted = interruptRecord("s1", "fp", previous, submitted);
    expect(interrupted).toMatchObject({ interrupted: true, authKey: "oauth-personal:none" });
    expect(interrupted).not.toHaveProperty("pendingTurn");
    expect(interrupted).not.toHaveProperty("deliveredCount");
    expect(interrupted).not.toHaveProperty("submittedHashes");
    const next = [...hist, user("steer"), user("next")];
    expect(canResumeSession(interrupted, next, "fp")).toBe(false);
    expect(canResumeSession(interruptRecord("s1", "fp", rec(hist), submitted), next, "fp")).toBe(true);
  });

  it("requires a checkpoint with a compatible fingerprint and history", () => {
    const next: LanguageModelV3Prompt = [sys, ...hist, user("q2")];
    expect(canResumeSession(undefined, next, "fp")).toBe(false);
    expect(canResumeSession(rec([]), next, "fp")).toBe(false);
    expect(canResumeSession(rec(hist), next, "other-fp")).toBe(false);
    expect(canResumeSession(rec(hist), [sys, user("q1")], "fp")).toBe(false);
  });

  it("replays when the interrupted input was edited or the delivery boundary is unknown", () => {
    const next: LanguageModelV3Prompt = [sys, ...hist, user("q2")];
    const submittedHashes = [...hist, user("q2")].map(hashMessage);
    expect(canResumeSession(rec(hist, { interrupted: true }), next, "fp")).toBe(false);
    expect(
      canResumeSession(rec(hist, { interrupted: true, submittedHashes }), [sys, ...hist, user("q2-edited")], "fp"),
    ).toBe(false);
    const legacy = rec(hist, { pendingTurn: true });
    expect(canResumeSession(legacy, next, "fp")).toBe(false);
    expect(decideSync(legacy, next, "fp", { recoverPendingTurn: true })).toEqual({
      kind: "changed",
      blocks: decideSync(undefined, next, "fp").blocks,
    });
  });

  it("does not restart a paused or interrupted turn with an empty delta", () => {
    expect(
      canResumeSession(rec(hist, { interrupted: true, submittedHashes: hist.map(hashMessage) }), [sys, ...hist], "fp"),
    ).toBe(false);
    expect(canResumeSession(rec(hist, { pendingTurn: true, deliveredCount: hist.length }), [sys, ...hist], "fp")).toBe(
      false,
    );
  });

  it("canResumeSession and decideSync still match prefix after model switch strips reasoning", () => {
    const asstWithReasoning: LanguageModelV3Message = {
      role: "assistant",
      content: [
        { type: "reasoning", text: "deep thinking" },
        { type: "text", text: "hello " },
        { type: "text", text: "world" },
      ],
    };
    const asstStripped: LanguageModelV3Message = {
      role: "assistant",
      content: [{ type: "text", text: "hello world" }],
    };
    const storedRecord = rec([user("q1"), asstWithReasoning]);
    const nextPrompt: LanguageModelV3Prompt = [sys, user("q1"), asstStripped, user("q2")];

    expect(canResumeSession(storedRecord, nextPrompt, "fp")).toBe(true);
    const sync = decideSync(storedRecord, nextPrompt, "fp");
    expect(sync).toEqual({
      kind: "continue",
      blocks: [{ type: "text", text: "q2" }],
      toolResults: [],
    });
  });
});

describe("decideSync recoverPendingTurn", () => {
  const hist = [user("q1")];

  it("preserves trailing user image attachments while checkpointing historical tool results", () => {
    const imgBytes = new Uint8Array([0x89, 0x50, 0x4e, 0x47]);
    const prompt: LanguageModelV3Prompt = [
      sys,
      ...hist,
      { role: "assistant", content: [{ type: "tool-call", toolCallId: "t1", toolName: "read", input: { path: "a" } }] },
      toolMsg("t1", "read", { type: "text", value: "file A" }),
      {
        role: "user",
        content: [
          { type: "text", text: "inspect this screenshot" },
          { type: "file", mediaType: "image/png", data: imgBytes },
        ],
      },
    ];
    const r = rec(hist, { pendingTurn: true, deliveredCount: hist.length });
    const d = decideSync(r, prompt, "fp", { recoverPendingTurn: true });
    expect(d.kind).toBe("catch-up");
    expect(d.blocks[0]).toEqual({
      type: "text",
      text: expect.stringContaining("file A"),
    });
    expect(d.blocks).toContainEqual({ type: "text", text: "inspect this screenshot" });
    expect(d.blocks).toContainEqual({
      type: "image",
      mimeType: "image/png",
      data: Buffer.from(imgBytes).toString("base64"),
    });
  });
});

describe("trailingUserStartIndex", () => {
  it("returns the index of trailing non-system user messages or undefined", () => {
    expect(trailingUserStartIndex([sys, user("a"), asst("b"), user("steer 1")])).toBe(2);
    expect(trailingUserStartIndex([sys, user("a"), asst("b"), user("steer 1"), user("steer 2")])).toBe(2);
    expect(trailingUserStartIndex([sys, user("a"), asst("b")])).toBeUndefined();
  });

  it("stops after lowered tool-media user messages (isToolMedia)", () => {
    const tool = toolMsg("c1", "read", { type: "text", value: "ok" });
    const toolMedia: LanguageModelV3Message = {
      role: "user",
      content: [
        { type: "text", text: "Attached media from tool result:" },
        { type: "file", data: new Uint8Array([1, 2, 3]), mediaType: "image/png" },
      ],
    };
    expect(isToolMedia(toolMedia)).toBe(true);
    expect(trailingUserStartIndex([sys, user("a"), asst("b"), tool, toolMedia, user("steer 1")])).toBe(4);
    expect(trailingUserStartIndex([sys, user("a"), asst("b"), tool, toolMedia, user("steer 1"), user("steer 2")])).toBe(
      4,
    );
    expect(trailingUserStartIndex([sys, user("a"), asst("b"), tool, toolMedia])).toBeUndefined();
  });
});

describe("decideForkDelta", () => {
  const hist = [user("q1"), asst("a1"), user("q2")];

  it("rejects missing, empty, interrupted, or pendingTurn records", () => {
    const prompt: LanguageModelV3Prompt = [sys, ...hist, asst("a2"), user("summarize")];
    expect(decideForkDelta(undefined, prompt)).toBeUndefined();
    expect(decideForkDelta(rec([]), prompt)).toBeUndefined();
    expect(decideForkDelta(rec(hist, { interrupted: true }), prompt)).toBeUndefined();
    expect(decideForkDelta(rec(hist, { pendingTurn: true }), prompt)).toBeUndefined();
  });

  it("rejects mid-conversation forks and mutated prefixes", () => {
    expect(decideForkDelta(rec(hist), [sys, user("q1"), asst("a1"), user("branch")])).toBeUndefined();
    expect(decideForkDelta(rec(hist), [sys, user("q1"), user("branch")])).toBeUndefined();
    expect(
      decideForkDelta(rec(hist), [sys, user("q1-edited"), asst("a1"), user("q2"), asst("a2"), user("summarize")]),
    ).toBeUndefined();
  });

  it("rejects when there is no non-empty delta after the prefix", () => {
    expect(decideForkDelta(rec(hist), [sys, ...hist])).toBeUndefined();
    expect(decideForkDelta(rec(hist), [sys, ...hist, asst("a2")])).toBeUndefined();
    expect(decideForkDelta(rec(hist), [sys, ...hist, asst("a2"), user("   ")])).toBeUndefined();
  });

  it("returns only trailing user blocks when record is an exact prefix", () => {
    expect(decideForkDelta(rec(hist), [sys, ...hist, asst("a2"), user("summarize")])).toEqual([
      { type: "text", text: "summarize" },
    ]);
    expect(decideForkDelta(rec(hist), [sys, ...hist, asst("a2"), user("part1"), user("part2")])).toEqual([
      { type: "text", text: "part1" },
      { type: "text", text: "part2" },
    ]);
  });

  it("packs non-user tail turns as a bounded checkpoint plus trailing user message", () => {
    const delta = decideForkDelta(
      rec([user("q1")]),
      [sys, user("q1"), asst("a1"), user("q2"), asst("a2"), user("summarize")],
      2_000,
    );
    expect(delta).toHaveLength(2);
    assert(delta?.[0]?.type === "text");
    expect(delta[0]).toMatchObject({ type: "text" });
    expect(delta[0].text).toContain("q2");
    expect(delta[0].text).not.toContain("q1");
    expect(delta[1]).toEqual({ type: "text", text: "summarize" });
  });
});
