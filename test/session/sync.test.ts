import type { LanguageModelV3Prompt } from "@ai-sdk/provider";
import { assert, describe, expect, it } from "vitest";
import { decideSync } from "../../packages/opencode/session/sync";
import { asst, rec, sys, toolMsg, user } from "./fixtures";

describe("decideSync", () => {
  it("fresh with single user message", () => {
    const d = decideSync(undefined, [sys, user("hi")], "fp");
    expect(d).toEqual({ kind: "fresh", blocks: [{ type: "text", text: "hi" }] });
  });

  it("fresh with history: checkpoint then last user", () => {
    const d = decideSync(undefined, [sys, user("a"), asst("b"), user("c")], "fp");
    expect(d.kind).toBe("fresh");
    expect(d.blocks).toHaveLength(2);
    const first = d.blocks[0];
    assert(first?.type === "text");
    expect(first.text).toContain("<conversation-checkpoint>");
    expect(first.text).toContain("b");
    expect(first.text).not.toContain("SYSTEM");
    expect(d.blocks[1]).toEqual({ type: "text", text: "c" });
  });

  it("fresh when history does not end with user", () => {
    const d = decideSync(undefined, [sys, user("a"), asst("b")], "fp");
    expect(d.kind).toBe("fresh");
    expect(d.blocks).toHaveLength(1);
  });

  it("continue with new user message after assistant output", () => {
    const hist = [user("a")];
    const d = decideSync(rec(hist), [sys, ...hist, asst("out"), user("next")], "fp");
    expect(d).toEqual({ kind: "continue", blocks: [{ type: "text", text: "next" }], toolResults: [] });
  });

  it("continue with tool results in prompt order", () => {
    const hist = [user("a")];
    const prompt: LanguageModelV3Prompt = [
      sys,
      ...hist,
      {
        role: "assistant",
        content: [
          { type: "tool-call", toolCallId: "c1", toolName: "x", input: {} },
          { type: "tool-call", toolCallId: "c2", toolName: "y", input: {} },
        ],
      },
      toolMsg("c1", "x", { type: "text", value: "r1" }),
      toolMsg("c2", "y", { type: "error-text", value: "bad" }),
    ];
    const d = decideSync(rec(hist), prompt, "fp");
    expect(d).toEqual({
      kind: "continue",
      blocks: [],
      toolResults: [
        { toolCallId: "c1", outcome: { text: "r1", isError: false } },
        { toolCallId: "c2", outcome: { text: "bad", isError: true } },
      ],
    });
  });

  it("continue with empty tail", () => {
    const hist = [user("a")];
    const d = decideSync(rec(hist), [sys, ...hist, asst("x")], "fp");
    expect(d).toEqual({ kind: "continue", blocks: [], toolResults: [] });
  });

  it("interrupted yields catch-up with checkpoint after prefix", () => {
    const hist = [user("a")];
    const d = decideSync(rec(hist, { interrupted: true }), [sys, ...hist, asst("partial"), user("n")], "fp");
    expect(d.kind).toBe("catch-up");
    expect(d.blocks).toHaveLength(1);
    assert(d.blocks[0]?.type === "text");
    expect(d.blocks[0].text).toContain("partial");
    expect(d.blocks[0].text).toContain("[user]");
  });

  it("several user messages yield catch-up with last user as block", () => {
    const hist = [user("a")];
    const d = decideSync(rec(hist), [...hist, user("b"), user("c")], "fp");
    expect(d.kind).toBe("catch-up");
    expect(d.blocks).toHaveLength(2);
    assert(d.blocks[0]?.type === "text");
    expect(d.blocks[0].text).toContain("b");
    expect(d.blocks[0].text).not.toContain("\nc");
    expect(d.blocks[1]).toEqual({ type: "text", text: "c" });
  });

  it("continue with tool results followed by user steering messages", () => {
    const hist = [user("a")];
    const single = decideSync(
      rec(hist),
      [...hist, toolMsg("c1", "n", { type: "text", value: "r1" }), user("steer")],
      "fp",
    );
    expect(single).toEqual({
      kind: "continue",
      toolResults: [{ toolCallId: "c1", outcome: { text: "r1", isError: false } }],
      blocks: [{ type: "text", text: "steer" }],
    });

    const multi = decideSync(
      rec(hist),
      [
        ...hist,
        toolMsg("c1", "n1", { type: "text", value: "r1" }),
        toolMsg("c2", "n2", { type: "error-text", value: "bad" }),
        user("steer 1"),
        user("steer 2"),
      ],
      "fp",
    );
    expect(multi).toEqual({
      kind: "continue",
      toolResults: [
        { toolCallId: "c1", outcome: { text: "r1", isError: false } },
        { toolCallId: "c2", outcome: { text: "bad", isError: true } },
      ],
      blocks: [
        { type: "text", text: "steer 1" },
        { type: "text", text: "steer 2" },
      ],
    });
  });

  it("non-steering user and tool mixes still yield catch-up", () => {
    const hist = [user("a")];
    const userThenTool = decideSync(
      rec(hist),
      [...hist, user("q"), toolMsg("c", "n", { type: "text", value: "r" })],
      "fp",
    );
    expect(userThenTool.kind).toBe("catch-up");

    const toolAsstUser = decideSync(
      rec(hist),
      [...hist, toolMsg("c", "n", { type: "text", value: "r" }), asst("mid"), user("q")],
      "fp",
    );
    expect(toolAsstUser.kind).toBe("catch-up");

    const toolUserTool = decideSync(
      rec(hist),
      [
        ...hist,
        toolMsg("c1", "n", { type: "text", value: "r1" }),
        user("q"),
        toolMsg("c2", "n", { type: "text", value: "r2" }),
      ],
      "fp",
    );
    expect(toolUserTool.kind).toBe("catch-up");
  });

  it("catch-up ending in non-user keeps single checkpoint block", () => {
    const hist = [user("a")];
    const d = decideSync(rec(hist, { interrupted: true }), [...hist, asst("x")], "fp");
    expect(d.kind).toBe("catch-up");
    expect(d.blocks).toHaveLength(1);
  });

  it("detects an edit to an earlier message even when new input follows", () => {
    const hist = [user("a"), asst("b"), user("c")];
    const edited = [user("a"), asst("EDIT"), user("c"), user("d")];
    expect(decideSync(rec(hist), edited, "fp").kind).toBe("changed");
  });

  it("treats shortened history as a change even when the prefix matches", () => {
    const hist = [user("a"), asst("b"), user("c")];
    expect(decideSync(rec(hist), [user("a")], "fp").kind).toBe("changed");
  });

  it("fingerprint mismatch is changed", () => {
    const hist = [user("a")];
    expect(decideSync(rec(hist), [...hist, user("b")], "other").kind).toBe("changed");
  });

  it("changed rebuilds from full history", () => {
    const d = decideSync(rec([user("z")]), [user("a"), asst("b"), user("c")], "fp");
    expect(d.kind).toBe("changed");
    expect(d.blocks).toHaveLength(2);
  });
});
