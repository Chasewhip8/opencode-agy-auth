import type { LanguageModelV3Message, LanguageModelV3Prompt } from "@ai-sdk/provider";
import { assert, describe, expect, it } from "vitest";
import { MAX_PROMPT_BYTES } from "../../packages/opencode/constants";
import { renderCheckpoint } from "../../packages/opencode/session/checkpoint";
import { decideSync } from "../../packages/opencode/session/sync";
import { asst, rec, sys, toolMsg, user } from "./fixtures";

describe("renderCheckpoint", () => {
  it("wraps and labels messages", () => {
    const out = renderCheckpoint([
      user("hello"),
      {
        role: "assistant",
        content: [
          { type: "reasoning", text: "thinking" },
          { type: "text", text: "hi" },
          { type: "tool-call", toolCallId: "c1", toolName: "grep", input: { q: 1 } },
        ],
      },
      toolMsg("c1", "grep", { type: "text", value: "found" }),
    ]);
    expect(out.startsWith("<conversation-checkpoint>")).toBe(true);
    expect(out.endsWith("</conversation-checkpoint>")).toBe(true);
    expect(out).toContain("[user]");
    expect(out).toContain("[assistant]");
    expect(out).toContain("hi");
    expect(out).not.toContain("thinking");
    expect(out).toContain('[tool-call:grep id=c1] {"q":1}');
    expect(out).toContain("[tool:grep id=c1]");
    expect(out).toContain("found");
  });

  it("omits assistant reasoning parts and skips reasoning-only assistant messages", () => {
    const out = renderCheckpoint([
      user("hello"),
      {
        role: "assistant",
        content: [{ type: "reasoning", text: "secret-only-thought" }],
      },
      {
        role: "assistant",
        content: [
          { type: "reasoning", text: "mixed-thought" },
          { type: "text", text: "visible reply" },
        ],
      },
    ]);
    expect(out).not.toContain("secret-only-thought");
    expect(out).not.toContain("mixed-thought");
    expect(out).toContain("visible reply");
    expect(out.match(/\[assistant\]/g)).toHaveLength(1);

    const reasoningOnly = renderCheckpoint([
      {
        role: "assistant",
        content: [{ type: "reasoning", text: "only-thinking" }],
      },
    ]);
    expect(reasoningOnly).toBe("<conversation-checkpoint>\n\n</conversation-checkpoint>");
  });

  it("renders user files and skips system messages", () => {
    const out = renderCheckpoint([
      sys,
      {
        role: "user",
        content: [{ type: "file", mediaType: "application/pdf", data: "AA", filename: "a.pdf" }],
      },
    ]);
    expect(out).toContain("[file omitted: a.pdf]");
    expect(out).not.toContain("SYSTEM");
  });

  it("renders isToolMedia as [tool] entry in checkpoints instead of [user]", () => {
    const mediaMsg: LanguageModelV3Message = {
      role: "user",
      content: [
        { type: "text", text: "Attached media from tool result:" },
        { type: "file", mediaType: "image/png", data: "QUJD", filename: "shot.png" },
      ],
    };
    const out = renderCheckpoint([
      user("goal"),
      toolMsg("c1", "capture", { type: "text", value: "captured" }),
      mediaMsg,
      user("follow-up"),
    ]);
    expect(out).toContain("[tool]\nAttached media from tool result:\n[file omitted: shot.png]");
    expect(out).not.toContain("[user]\nAttached media from tool result:");
    expect(out).toContain("[user]\ngoal");
    expect(out).toContain("[user]\nfollow-up");
  });
});

describe("checkpoint byte budgeting", () => {
  const bytesOf = (s: string) => Buffer.byteLength(s, "utf8");
  const blocksBytes = (blocks: Array<{ type: string; text?: string }>) =>
    blocks
      .filter((b): b is { type: "text"; text: string } => b.type === "text")
      .reduce((sum, b, i) => sum + bytesOf(b.text) + (i > 0 ? 2 : 0), 0);

  it("leaves small checkpoints verbatim with no omission markers", () => {
    const out = renderCheckpoint([
      user("hello"),
      asst("reply"),
      toolMsg("c1", "read", { type: "text", value: "small output" }),
    ]);
    expect(out).not.toContain("omitted");
    expect(out).toContain("small output");
  });

  it("shrinks oversized tool outputs oldest-first within the default 160 KB cap while keeping trailing template intact", () => {
    const template = "<template>\n## Objective\n## Work State\n## Next Move\n</template>";
    const prompt: LanguageModelV3Prompt = [
      sys,
      user("initial task"),
      asst("reading files"),
      toolMsg("c1", "read", { type: "text", value: `OLD1-START\n${"a".repeat(80_000)}\nOLD1-END` }),
      toolMsg("c2", "read", { type: "text", value: `OLD2-START\n${"b".repeat(80_000)}\nOLD2-END` }),
      toolMsg("c3", "read", { type: "text", value: `OLD3-START\n${"c".repeat(80_000)}\nOLD3-END` }),
      asst("final check"),
      toolMsg("c4", "shell", { type: "text", value: "RECENT-TOOL-OUTPUT" }),
      user(template),
    ];
    const d = decideSync(undefined, prompt, "fp");
    expect(d.kind).toBe("fresh");
    expect(d.blocks).toHaveLength(2);
    expect(d.blocks[1]).toEqual({ type: "text", text: template });
    expect(blocksBytes(d.blocks)).toBeLessThanOrEqual(MAX_PROMPT_BYTES);
    assert(d.blocks[0]?.type === "text");
    const checkpoint = d.blocks[0].text;
    expect(checkpoint).toContain("OLD1-START");
    expect(checkpoint).toContain("OLD1-END");
    expect(checkpoint).toContain("bytes omitted");
    expect(checkpoint).toContain("RECENT-TOOL-OUTPUT");
    expect(checkpoint).toContain("initial task");
  });

  it("steps tool output shrinkage down through 4 KB, 1 KB, and stub tiers", () => {
    const msgs: LanguageModelV3Message[] = [
      user("goal"),
      toolMsg("c1", "read", { type: "text", value: "x".repeat(10_000) }),
      toolMsg("c2", "read", { type: "text", value: "y".repeat(10_000) }),
    ];

    const tier2 = renderCheckpoint(msgs, 3_500);
    expect(bytesOf(tier2)).toBeLessThanOrEqual(3_500);
    expect(tier2).toContain("bytes omitted");
    expect(tier2).not.toContain("tool output omitted:");

    const tier3 = renderCheckpoint(msgs, 400);
    expect(bytesOf(tier3)).toBeLessThanOrEqual(400);
    expect(tier3).toContain("[tool output omitted: 10000 bytes]");
  });

  it("preserves both template and retry prompt in compaction attempt 2 shape", () => {
    const template = "<template>\n## Objective\n## Requirements\n## Work State\n## Next Move\n</template>";
    const retry = "The previous response did not fill in the required summary template. Try again.";
    const prompt: LanguageModelV3Prompt = [
      sys,
      user("start"),
      toolMsg("c1", "read", { type: "text", value: "z".repeat(250_000) }),
      asst("working"),
      user(template),
      user(retry),
    ];
    const d = decideSync(undefined, prompt, "fp");
    expect(d.blocks).toHaveLength(2);
    expect(d.blocks[1]).toEqual({ type: "text", text: retry });
    expect(blocksBytes(d.blocks)).toBeLessThanOrEqual(MAX_PROMPT_BYTES);
    assert(d.blocks[0]?.type === "text");
    const checkpoint = d.blocks[0].text;
    expect(checkpoint).toContain(template);
  });

  it("caps oversized tool-call input JSON oldest-first", () => {
    const msgs: LanguageModelV3Message[] = [
      user("write files"),
      {
        role: "assistant",
        content: [
          { type: "text", text: "writing old" },
          { type: "tool-call", toolCallId: "tc1", toolName: "write", input: { content: "W".repeat(10_000) } },
        ],
      },
      {
        role: "assistant",
        content: [
          { type: "text", text: "writing new" },
          { type: "tool-call", toolCallId: "tc2", toolName: "write", input: { content: "small" } },
        ],
      },
    ];
    const out = renderCheckpoint(msgs, 3_000);
    expect(bytesOf(out)).toBeLessThanOrEqual(3_000);
    expect(out).toContain("[tool-call:write id=tc1]");
    expect(out).toContain("bytes omitted");
    expect(out).toContain('[tool-call:write id=tc2] {"content":"small"}');
  });

  it("omits reasoning from all assistant messages while preserving text and tool calls under budgeting", () => {
    const msgs: LanguageModelV3Message[] = [
      user("q"),
      {
        role: "assistant",
        content: [
          { type: "reasoning", text: `OLD-THINK-${"r".repeat(2_500)}` },
          { type: "text", text: "OLD-ANSWER" },
          { type: "tool-call", toolCallId: "tc1", toolName: "read", input: { path: "a.ts" } },
        ],
      },
      {
        role: "assistant",
        content: [
          { type: "reasoning", text: "NEW-THINK" },
          { type: "text", text: "NEW-ANSWER" },
        ],
      },
    ];
    const out = renderCheckpoint(msgs, 1_000);
    expect(bytesOf(out)).toBeLessThanOrEqual(1_000);
    expect(out).not.toContain("OLD-THINK");
    expect(out).not.toContain("NEW-THINK");
    expect(out).toContain("OLD-ANSWER");
    expect(out).toContain('[tool-call:read id=tc1] {"path":"a.ts"}');
    expect(out).toContain("NEW-ANSWER");
  });

  it("evicts oldest entries while pinning a small initial user message and keeping newest entries", () => {
    const msgs: LanguageModelV3Message[] = [
      user("INITIAL-GOAL"),
      ...Array.from({ length: 15 }, (_, i) => asst(`turn-${i}-${"m".repeat(120)}`)),
      user("LATEST-USER"),
    ];
    const out = renderCheckpoint(msgs, 600);
    expect(bytesOf(out)).toBeLessThanOrEqual(600);
    expect(out).toContain("INITIAL-GOAL");
    expect(out).toMatch(/\[\d+ earlier messages? omitted\]/);
    expect(out).toContain("LATEST-USER");
    expect(out).not.toContain("turn-0-");
  });

  it("evicts an oversized initial user message when pinning it would starve newer turns", () => {
    const msgs: LanguageModelV3Message[] = [
      user(`HUGE-INITIAL-${"h".repeat(800)}`),
      asst("middle"),
      user("LATEST-KEEP"),
    ];
    const out = renderCheckpoint(msgs, 400);
    expect(bytesOf(out)).toBeLessThanOrEqual(400);
    expect(out).not.toContain("HUGE-INITIAL");
    expect(out).toMatch(/\[1 earlier message omitted\]/);
    expect(out).toContain("LATEST-KEEP");
  });

  it("hard-clamps oversized single entries cleanly without splitting multi-byte UTF-8 characters", () => {
    // With 8 bytes for the head and 7 for the tail, only the label and one emoji fit.
    expect(renderCheckpoint([user("😀".repeat(20))], 96)).toBe(
      "<conversation-checkpoint>\n[user]\n\n[... 76 bytes omitted ...]\n😀\n</conversation-checkpoint>",
    );
    const emojiText = "😀日本語".repeat(300);
    const out = renderCheckpoint([user(emojiText)], 400);
    expect(bytesOf(out)).toBeLessThanOrEqual(400);
    expect(out).not.toContain("\uFFFD");
    expect(out.startsWith("<conversation-checkpoint>\n")).toBe(true);
    expect(out.endsWith("\n</conversation-checkpoint>")).toBe(true);

    const toolOut = renderCheckpoint(
      [user("u"), toolMsg("c1", "read", { type: "text", value: "😀日本語".repeat(600) })],
      1_500,
    );
    expect(bytesOf(toolOut)).toBeLessThanOrEqual(1_500);
    expect(toolOut).not.toContain("\uFFFD");
  });

  it("budgets interrupted catch-up checkpoints", () => {
    const hist = [user("a")];
    const prompt: LanguageModelV3Prompt = [
      sys,
      ...hist,
      toolMsg("c1", "read", { type: "text", value: "k".repeat(20_000) }),
      user("after-interrupt"),
    ];
    const d = decideSync(rec(hist, { interrupted: true }), prompt, "fp", { maxBytes: 2_000 });
    expect(d.kind).toBe("catch-up");
    expect(d.blocks).toHaveLength(1);
    expect(blocksBytes(d.blocks)).toBeLessThanOrEqual(2_000);
    assert(d.blocks[0]?.type === "text");
    expect(d.blocks[0].text).toContain("after-interrupt");
  });

  it("omits checkpoint when trailing user block leaves no room for wrapper", () => {
    const bigTrailing = "T".repeat(500);
    const d = decideSync(undefined, [user("old"), asst("mid"), user(bigTrailing)], "fp", { maxBytes: 520 });
    expect(d.kind).toBe("fresh");
    expect(d.blocks).toEqual([{ type: "text", text: bigTrailing }]);
  });

  it.each([20, 65])("fits %i bytes even without space for the wrapper or omission marker", (maxBytes) => {
    const out = renderCheckpoint([user("hello world ".repeat(10))], maxBytes);
    expect(bytesOf(out)).toBeLessThanOrEqual(maxBytes);
  });

  it("hard-clamps oversized last entry in multi-turn history and handles mixed trailing user blocks", () => {
    const clamped = renderCheckpoint([user("early"), asst("L".repeat(600))], 300);
    expect(bytesOf(clamped)).toBeLessThanOrEqual(300);
    expect(clamped).toContain("[1 earlier message omitted]");

    const multi = decideSync(
      undefined,
      [
        user("early"),
        {
          role: "user",
          content: [
            { type: "file", mediaType: "image/png", data: "AA" },
            { type: "text", text: "part-1" },
            { type: "text", text: "part-2" },
          ],
        },
      ],
      "fp",
      { maxBytes: 2_000 },
    );
    expect(multi.blocks).toHaveLength(4);
    expect(blocksBytes(multi.blocks)).toBeLessThanOrEqual(2_000);

    const imageOnly = decideSync(
      undefined,
      [
        user("early"),
        {
          role: "user",
          content: [{ type: "file", mediaType: "image/png", data: "AA" }],
        },
      ],
      "fp",
      { maxBytes: 2_000 },
    );
    expect(imageOnly.blocks).toHaveLength(2);
    expect(imageOnly.blocks[1]).toEqual({ type: "image", data: "AA", mimeType: "image/png" });
  });
});
