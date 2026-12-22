import type { LanguageModelV3Message, LanguageModelV3Prompt, LanguageModelV3ToolResultOutput } from "@ai-sdk/provider";
import { assert, describe, expect, it } from "vitest";
import { AGY_ACP_PROVIDER_ID } from "../../packages/opencode/constants";
import { isToolMedia } from "../../packages/opencode/session/messages";
import { decideSync } from "../../packages/opencode/session/sync";
import { asst, rec, sys, toolMsg, user } from "./fixtures";

describe("user attachments", () => {
  it("converts images and urls in user content", () => {
    const d = decideSync(
      undefined,
      [
        {
          role: "user",
          content: [
            { type: "file", mediaType: "image/png", data: new Uint8Array([1, 2, 3]) },
            { type: "file", mediaType: "image/jpeg", data: "QUJD" },
            { type: "file", mediaType: "image/gif", data: new URL("https://x.test/a.gif") },
            { type: "file", mediaType: "application/pdf", data: "AA" },
          ],
        },
      ],
      "fp",
    );
    expect(d.blocks).toEqual([
      { type: "image", data: "AQID", mimeType: "image/png" },
      { type: "image", data: "QUJD", mimeType: "image/jpeg" },
      { type: "text", text: "[image url: https://x.test/a.gif]" },
      {
        type: "resource",
        resource: { uri: "file:///attachments/attachment", mimeType: "application/pdf", blob: "AA" },
      },
    ]);
  });

  it("converts audio, video and pdf attachments and notes the rest", () => {
    const d = decideSync(
      undefined,
      [
        {
          role: "user",
          content: [
            { type: "file", mediaType: "audio/wav", data: new Uint8Array([1, 2, 3]) },
            { type: "file", mediaType: "video/mp4", filename: "my clip.mp4", data: "VklE" },
            { type: "file", mediaType: "application/pdf", filename: " ", data: new Uint8Array([65]) },
            { type: "file", mediaType: "video/mp4", data: new URL("https://x.test/v.mp4") },
            { type: "file", mediaType: "audio/mpeg", data: new URL("https://x.test/a.mp3") },
            { type: "file", mediaType: "text/csv", filename: "data.csv", data: "YQ==" },
            { type: "file", data: "YQ==" },
          ],
        },
      ] as LanguageModelV3Prompt,
      "fp",
    );
    expect(d.blocks).toEqual([
      { type: "audio", data: "AQID", mimeType: "audio/wav" },
      { type: "resource", resource: { uri: "file:///attachments/my%20clip.mp4", mimeType: "video/mp4", blob: "VklE" } },
      {
        type: "resource",
        resource: { uri: "file:///attachments/attachment", mimeType: "application/pdf", blob: "QQ==" },
      },
      { type: "text", text: "[file url: https://x.test/v.mp4]" },
      { type: "text", text: "[audio url: https://x.test/a.mp3]" },
      { type: "text", text: "[file omitted: data.csv]" },
      { type: "text", text: "[file omitted: attachment]" },
    ]);
  });

  it("prepends Attached image / Attached audio filename note in userBlocks when filename is present", () => {
    const d = decideSync(
      undefined,
      [
        {
          role: "user",
          content: [
            { type: "file", mediaType: "image/png", filename: "diagram.png", data: new Uint8Array([1, 2, 3]) },
            { type: "file", mediaType: "audio/wav", filename: "memo.wav", data: "QUJD" },
            { type: "file", mediaType: "image/jpeg", filename: "   ", data: "REVG" },
            { type: "file", mediaType: "audio/mpeg", data: "R0hJ" },
            { type: "file", mediaType: "application/pdf", filename: "spec.pdf", data: "AA" },
            { type: "file", mediaType: "image/gif", filename: "a.gif", data: new URL("https://x.test/a.gif") },
          ],
        },
      ],
      "fp",
    );
    expect(d.blocks).toEqual([
      { type: "text", text: "Attached image: diagram.png" },
      { type: "image", data: "AQID", mimeType: "image/png" },
      { type: "text", text: "Attached audio: memo.wav" },
      { type: "audio", data: "QUJD", mimeType: "audio/wav" },
      { type: "image", data: "REVG", mimeType: "image/jpeg" },
      { type: "audio", data: "R0hJ", mimeType: "audio/mpeg" },
      { type: "resource", resource: { uri: "file:///attachments/spec.pdf", mimeType: "application/pdf", blob: "AA" } },
      { type: "text", text: "[image url: https://x.test/a.gif]" },
    ]);
  });
});

describe("tool results", () => {
  it("converts every tool output shape", () => {
    const hist = [user("a")];
    const outs: LanguageModelV3ToolResultOutput[] = [
      { type: "json", value: { a: 1 } },
      { type: "error-json", value: [1] },
      { type: "execution-denied" },
      { type: "execution-denied", reason: "no" },
      {
        type: "content",
        value: [
          { type: "text", text: "t" },
          { type: "file-url", url: "u" },
        ],
      },
    ];
    const d = decideSync(rec(hist), [...hist, ...outs.map((o) => toolMsg("c", "n", o))], "fp");
    assert(d.kind === "continue");
    expect(d.toolResults.map((r) => r.outcome)).toEqual([
      { text: '{"a":1}', isError: false },
      { text: "[1]", isError: true },
      { text: "Execution denied", isError: true },
      { text: "no", isError: true },
      { text: "t\n[file-url]", isError: false },
    ]);
  });

  it("keeps tool-result images and notes other attachments", () => {
    const hist = [user("a")];
    const out = {
      type: "content",
      value: [
        { type: "text", text: "shot" },
        { type: "image-data", data: "AAA", mediaType: "image/png" },
        { type: "media", data: "BBB", mediaType: "image/jpeg" },
        { type: "file-data", data: "CCC", mediaType: "image/webp" },
        { type: "file-data", data: "DDD", mediaType: "application/pdf", filename: "spec.pdf" },
        { type: "media", data: "EEE", mediaType: "audio/wav" },
        { type: "image-url", url: "https://x/y.png" },
      ],
    };
    // Legacy "media" results can still appear in saved history.
    const d = decideSync(rec(hist), [...hist, toolMsg("c", "n", out as LanguageModelV3ToolResultOutput)], "fp");
    assert(d.kind === "continue");
    expect(d.toolResults[0]?.outcome).toEqual({
      text: "shot\n[file omitted: spec.pdf]\n[file omitted: audio/wav]\n[image url: https://x/y.png]",
      isError: false,
      images: [
        { data: "AAA", mimeType: "image/png" },
        { data: "BBB", mimeType: "image/jpeg" },
        { data: "CCC", mimeType: "image/webp" },
      ],
    });
  });

  it("sets isError true on text tool output when providerOptions flags toolError", () => {
    const hist = [user("a")];
    const flagged = (
      id: string,
      output: LanguageModelV3ToolResultOutput,
      flags: Record<string, boolean>,
    ): LanguageModelV3Message => ({
      role: "tool",
      content: [
        {
          type: "tool-result",
          toolCallId: id,
          toolName: "shell",
          output,
          providerOptions: { [AGY_ACP_PROVIDER_ID]: flags },
        },
      ],
    });
    const d = decideSync(
      rec(hist),
      [
        ...hist,
        flagged("c1", { type: "text", value: "permission denied" }, { toolError: true, toolAborted: false }),
        flagged("c2", { type: "json", value: { err: 1 } }, { toolError: true, toolAborted: false }),
        flagged("c3", { type: "content", value: [{ type: "text", text: "oops" }] }, { toolError: true }),
        flagged("c4", { type: "text", value: "fine" }, { toolError: false, toolAborted: false }),
      ],
      "fp",
    );
    expect(d).toEqual({
      kind: "continue",
      blocks: [],
      toolResults: [
        { toolCallId: "c1", outcome: { text: "permission denied", isError: true } },
        { toolCallId: "c2", outcome: { text: '{"err":1}', isError: true } },
        { toolCallId: "c3", outcome: { text: "oops", isError: true } },
        { toolCallId: "c4", outcome: { text: "fine", isError: false } },
      ],
    });
  });

  it("prepares a recovery checkpoint when OpenCode reports an aborted tool", () => {
    const hist = [user("a")];
    const abortedTool: LanguageModelV3Message = {
      role: "tool",
      content: [
        {
          type: "tool-result",
          toolCallId: "c1",
          toolName: "shell",
          output: { type: "text", value: "Tool execution aborted" },
          providerOptions: { [AGY_ACP_PROVIDER_ID]: { toolError: true, toolAborted: true } },
        },
      ],
    };

    const abortedOnly = decideSync(rec(hist), [...hist, abortedTool], "fp");
    expect(abortedOnly.kind).toBe("continue");
    if (abortedOnly.kind !== "continue") throw new Error("expected continue");
    expect(abortedOnly.blocks).toEqual([]);
    expect(abortedOnly.toolResults).toEqual([
      { toolCallId: "c1", outcome: { text: "Tool execution aborted", isError: true } },
    ]);
    expect(abortedOnly.abortedBlocks).toHaveLength(1);
    const onlyBlock = abortedOnly.abortedBlocks?.[0];
    assert(onlyBlock?.type === "text");
    expect(onlyBlock.text).toContain("<conversation-checkpoint>");
    expect(onlyBlock.text).toContain("Tool execution aborted");

    const abortedWithUser = decideSync(rec(hist), [...hist, abortedTool, user("try another way")], "fp");
    expect(abortedWithUser.kind).toBe("continue");
    if (abortedWithUser.kind !== "continue") throw new Error("expected continue");
    expect(abortedWithUser.blocks).toEqual([{ type: "text", text: "try another way" }]);
    expect(abortedWithUser.abortedBlocks).toHaveLength(2);
    assert(abortedWithUser.abortedBlocks?.[0]?.type === "text");
    expect(abortedWithUser.abortedBlocks[0].text).toContain("<conversation-checkpoint>");
    expect(abortedWithUser.abortedBlocks[0].text).toContain("Tool execution aborted");
    expect(abortedWithUser.abortedBlocks[1]).toEqual({ type: "text", text: "try another way" });
  });
});

describe("tool media", () => {
  it("identifies OpenCode lowered tool media user messages with isToolMedia", () => {
    const mediaMsg: LanguageModelV3Message = {
      role: "user",
      content: [
        { type: "text", text: "Attached media from tool result:" },
        { type: "file", mediaType: "image/png", data: "AA" },
      ],
    };
    const multiMediaMsg: LanguageModelV3Message = {
      role: "user",
      content: [
        { type: "text", text: "Attached media from tool result:" },
        { type: "file", mediaType: "image/png", data: "AA" },
        { type: "file", mediaType: "application/pdf", data: "BB", filename: "doc.pdf" },
      ],
    };
    expect(isToolMedia(mediaMsg)).toBe(true);
    expect(isToolMedia(multiMediaMsg)).toBe(true);

    expect(isToolMedia(sys)).toBe(false);
    expect(isToolMedia(asst("Attached media from tool result:"))).toBe(false);
    expect(isToolMedia(toolMsg("c1", "read", { type: "text", value: "ok" }))).toBe(false);
    expect(isToolMedia(user("Attached media from tool result:"))).toBe(false);
    expect(isToolMedia({ role: "user", content: [] })).toBe(false);
    expect(
      isToolMedia({
        role: "user",
        content: [
          { type: "text", text: "Something else:" },
          { type: "file", mediaType: "image/png", data: "AA" },
        ],
      }),
    ).toBe(false);
    expect(
      isToolMedia({
        role: "user",
        content: [
          { type: "file", mediaType: "image/png", data: "AA" },
          { type: "file", mediaType: "image/jpeg", data: "BB" },
        ],
      }),
    ).toBe(false);
    expect(
      isToolMedia({
        role: "user",
        content: [
          { type: "text", text: "Attached media from tool result:" },
          { type: "file", mediaType: "image/png", data: "AA" },
          { type: "text", text: "extra user text" },
        ],
      }),
    ).toBe(false);
  });

  const mediaMsg: LanguageModelV3Message = {
    role: "user",
    content: [
      { type: "text", text: "Attached media from tool result:" },
      { type: "file", mediaType: "image/png", data: "QUJD" },
    ],
  };

  it("adds trailing media to the last tool result without overwriting inline images", () => {
    const hist = [user("a")];
    const attachments: LanguageModelV3Message = {
      role: "user",
      content: [
        { type: "text", text: "Attached media from tool result:" },
        { type: "file", mediaType: "image/jpeg", data: new Uint8Array([1, 2, 3]), filename: "extra.jpg" },
        { type: "file", mediaType: "application/pdf", data: "UEs=", filename: "report.pdf" },
        { type: "file", mediaType: "image/png", data: new URL("https://x.test/shot.png") },
        { type: "file", mediaType: "audio/mpeg", data: new URL("https://x.test/clip.mp3") },
        { type: "file", mediaType: "application/pdf", data: new URL("https://x.test/doc.pdf") },
      ],
    };
    const inlineTool = toolMsg("c2", "screenshot", {
      type: "content",
      value: [
        { type: "text", text: "shot" },
        { type: "image-data", data: "INLINE", mediaType: "image/png" },
      ],
    });
    const d = decideSync(
      rec(hist),
      [...hist, toolMsg("c1", "read", { type: "text", value: "first" }), inlineTool, attachments],
      "fp",
    );
    expect(d).toEqual({
      kind: "continue",
      blocks: [],
      toolResults: [
        { toolCallId: "c1", outcome: { text: "first", isError: false } },
        {
          toolCallId: "c2",
          outcome: {
            text:
              "shot\n[file omitted: report.pdf]\n[image url: https://x.test/shot.png]\n" +
              "[audio url: https://x.test/clip.mp3]\n[file url: https://x.test/doc.pdf]",
            isError: false,
            images: [
              { data: "INLINE", mimeType: "image/png" },
              { data: "AQID", mimeType: "image/jpeg" },
            ],
          },
        },
      ],
    });
  });

  it("adds media to an empty result without a leading newline", () => {
    const hist = [user("a")];
    const emptyTextTool = toolMsg("c3", "capture", { type: "text", value: "" });
    const dEmpty = decideSync(
      rec(hist),
      [
        ...hist,
        emptyTextTool,
        {
          role: "user",
          content: [
            { type: "text", text: "Attached media from tool result:" },
            { type: "file", mediaType: "text/csv", data: "YQ==", filename: "data.csv" },
            { type: "file", mediaType: "image/png", data: "QUJD" },
          ],
        },
      ],
      "fp",
    );
    expect(dEmpty).toEqual({
      kind: "continue",
      blocks: [],
      toolResults: [
        {
          toolCallId: "c3",
          outcome: {
            text: "[file omitted: data.csv]",
            isError: false,
            images: [{ data: "QUJD", mimeType: "image/png" }],
          },
        },
      ],
    });
  });

  it("omits unsupported tool attachments with a note, not an empty image list", () => {
    const hist = [user("a")];
    const dPdfOnly = decideSync(
      rec(hist),
      [
        ...hist,
        toolMsg("c3b", "read", { type: "text", value: "loaded" }),
        {
          role: "user",
          content: [
            { type: "text", text: "Attached media from tool result:" },
            { type: "file", mediaType: "application/pdf", data: "UEs=", filename: "spec.pdf" },
          ],
        },
      ],
      "fp",
    );
    expect(dPdfOnly).toEqual({
      kind: "continue",
      blocks: [],
      toolResults: [{ toolCallId: "c3b", outcome: { text: "loaded\n[file omitted: spec.pdf]", isError: false } }],
    });
  });

  it("preserves attachments when there is no preceding tool result", () => {
    const hist = [user("a")];
    const dNoResults = decideSync(rec(hist), [...hist, { role: "tool", content: [] }, mediaMsg], "fp");
    expect(dNoResults.kind).toBe("continue");
    if (dNoResults.kind !== "continue") throw new Error("expected continue");
    expect(dNoResults.toolResults).toEqual([]);
    expect(dNoResults.blocks.length).toBeGreaterThan(0);
  });

  it("keeps tool media in the recovery prompt after an abort", () => {
    const hist = [user("a")];
    const abortedTool: LanguageModelV3Message = {
      role: "tool",
      content: [
        {
          type: "tool-result",
          toolCallId: "c4",
          toolName: "capture",
          output: { type: "text", value: "aborted" },
          providerOptions: { [AGY_ACP_PROVIDER_ID]: { toolError: true, toolAborted: true } },
        },
      ],
    };
    const imgMedia: LanguageModelV3Message = {
      role: "user",
      content: [
        { type: "text", text: "Attached media from tool result:" },
        { type: "file", mediaType: "image/png", data: "QUJD", filename: "cap.png" },
      ],
    };
    const dAborted = decideSync(rec(hist), [...hist, abortedTool, imgMedia], "fp");
    expect(dAborted.kind).toBe("continue");
    if (dAborted.kind !== "continue") throw new Error("expected continue");
    expect(dAborted.blocks).toEqual([]);
    expect(dAborted.toolResults).toEqual([
      {
        toolCallId: "c4",
        outcome: { text: "aborted", isError: true, images: [{ data: "QUJD", mimeType: "image/png" }] },
      },
    ]);
    expect(dAborted.abortedBlocks).toContainEqual({ type: "image", data: "QUJD", mimeType: "image/png" });
  });

  it("keeps real user input separate from the preceding tool media", () => {
    const hist = [user("a")];
    const d = decideSync(
      rec(hist),
      [...hist, toolMsg("c1", "read", { type: "text", value: "ok" }), mediaMsg, user("steer 1"), user("steer 2")],
      "fp",
    );
    expect(d).toEqual({
      kind: "continue",
      toolResults: [
        {
          toolCallId: "c1",
          outcome: { text: "ok", isError: false, images: [{ data: "QUJD", mimeType: "image/png" }] },
        },
      ],
      blocks: [
        { type: "text", text: "steer 1" },
        { type: "text", text: "steer 2" },
      ],
    });
  });

  it("catches up when an assistant message follows tool media", () => {
    const hist = [user("a")];
    const mixed = decideSync(
      rec(hist),
      [...hist, toolMsg("c1", "read", { type: "text", value: "ok" }), mediaMsg, asst("mid"), user("later")],
      "fp",
    );
    expect(mixed.kind).toBe("catch-up");
  });
});
