import { describe, expect, it } from "vitest";
import { fingerprintOf, hashMessage, renderToolIndex } from "../../packages/opencode/session/prompt";
import { sys, user } from "./fixtures";

describe("hashMessage / fingerprintOf", () => {
  it("ignores providerOptions and key order", () => {
    const a = hashMessage({ role: "user", content: [{ type: "text", text: "x" }] });
    const b = hashMessage({
      role: "user",
      content: [{ text: "x", type: "text", providerOptions: { a: { b: 1 } } }],
      providerOptions: { z: {} },
    });
    expect(a).toBe(b);
    expect(hashMessage(user("y"))).not.toBe(a);
  });

  it("hashes binary data as base64", () => {
    const m1 = hashMessage({
      role: "user",
      content: [{ type: "file", mediaType: "image/png", data: new Uint8Array([1, 2, 3]) }],
    });
    const m2 = hashMessage({
      role: "user",
      content: [{ type: "file", mediaType: "image/png", data: "AQID" }],
    });
    expect(m1).toBe(m2);
  });

  it("hashMessage ignores reasoning parts on assistant messages", () => {
    const plain = hashMessage({
      role: "assistant",
      content: [{ type: "text", text: "answer" }],
    });
    const withReasoning = hashMessage({
      role: "assistant",
      content: [
        { type: "reasoning", text: "first thought" },
        { type: "text", text: "answer" },
      ],
    });
    const withDifferentReasoning = hashMessage({
      role: "assistant",
      content: [
        { type: "reasoning", text: "completely different thought" },
        { type: "text", text: "answer" },
        { type: "reasoning", text: "trailing thought" },
      ],
    });
    expect(withReasoning).toBe(plain);
    expect(withDifferentReasoning).toBe(plain);
    expect(
      hashMessage({
        role: "assistant",
        content: [{ type: "reasoning", text: "only reasoning" }],
      }),
    ).toBe(hashMessage({ role: "assistant", content: [] }));
  });

  it("hashMessage coalesces adjacent text parts", () => {
    const merged = hashMessage({
      role: "assistant",
      content: [{ type: "text", text: "hi there" }],
    });
    const split = hashMessage({
      role: "assistant",
      content: [
        { type: "text", text: "hi " },
        { type: "text", text: "there" },
      ],
    });
    const splitAcrossReasoning = hashMessage({
      role: "assistant",
      content: [
        { type: "text", text: "hi " },
        { type: "reasoning", text: "interleaved" },
        { type: "text", text: "there" },
      ],
    });
    // Keep compatibility with hashes persisted by 1.6.2.
    expect(merged).toBe("08b1d2938ebab2a7dd4d954997c553f7708f93e66732e3fb2dab6cdd99982e1e");
    expect(split).toBe(merged);
    expect(splitAcrossReasoning).toBe(merged);
    expect(
      hashMessage({
        role: "assistant",
        content: [
          { type: "text", text: "" },
          { type: "text", text: "" },
        ],
      }),
    ).toBe(hashMessage({ role: "assistant", content: [] }));

    const separatedByTool = hashMessage({
      role: "assistant",
      content: [
        { type: "text", text: "hi " },
        { type: "tool-call", toolCallId: "c1", toolName: "read", input: { path: "a" } },
        { type: "text", text: "there" },
      ],
    });
    expect(separatedByTool).not.toBe(merged);
    expect(hashMessage(sys)).toBe(hashMessage({ role: "system", content: "SYSTEM" }));
  });

  it("fingerprint depends on each input and sorts tools", () => {
    const t1 = { name: "a", inputSchema: {} };
    const t2 = { name: "b", inputSchema: {} };
    const A = { method: "api", identity: "x" };
    expect(fingerprintOf).toHaveLength(4);
    const base = fingerprintOf("s", [t1, t2], A);
    expect(base).toBe("9999eaf6e3bc73cdc537b30c0013578aa0afa74ce51f832464fd6a4af204e6cf");
    expect(fingerprintOf("s", [t2, t1], A)).toBe(base);
    expect(fingerprintOf("s2", [t1, t2], A)).not.toBe(base);
    expect(fingerprintOf("s", [t1], A)).not.toBe(base);
    expect(fingerprintOf("s", [t1, t2], { method: "oauth", identity: "x" })).not.toBe(base);
    expect(fingerprintOf("s", [t1, t2], { method: "api", identity: "y" })).not.toBe(base);
    expect(fingerprintOf("s", [t1, t2], A, "/tmp/dir-a")).not.toBe(base);
  });

  it("fingerprint includes cwd when provided and matches omitted vs undefined", () => {
    const t1 = { name: "a", inputSchema: {} };
    const A = { method: "api", identity: "x" };
    const omitted = fingerprintOf("s", [t1], A);
    const explicitUndefined = fingerprintOf("s", [t1], A, undefined);
    const dirA = fingerprintOf("s", [t1], A, "/tmp/dir-a");
    const dirB = fingerprintOf("s", [t1], A, "/tmp/dir-b");

    expect(explicitUndefined).toBe(omitted);
    expect(dirA).not.toBe(omitted);
    expect(dirB).not.toBe(dirA);
    expect(fingerprintOf("s", [t1], A, "/tmp/dir-a")).toBe(dirA);
  });
});

describe("renderToolIndex", () => {
  it("tool index lists tools and bridge name", () => {
    const out = renderToolIndex([
      { name: "alpha", description: "First line\nsecond", inputSchema: {} },
      { name: "beta", inputSchema: {} },
    ]);
    expect(out).toContain("call_mcp_tool");
    expect(out).toContain("opencode-bridge_bridge");
    expect(out).toContain("- alpha: First line");
    expect(out).not.toContain("second");
    expect(out.match(/beta/g)).toHaveLength(1);
    expect(renderToolIndex([])).toBe("");
  });

  it("tool index steers all reads to the OpenCode read tool", () => {
    const out = renderToolIndex([{ name: "read", inputSchema: {} }]);
    expect(out).toContain(
      "Read files with the OpenCode read tool through call_mcp_tool; agy built-in read_file is disabled.",
    );
    expect(out).not.toContain("inside the workspace");
    expect(out).toContain("OpenCode read tool");
  });

  it("tool index shows argument shapes", () => {
    const out = renderToolIndex([
      {
        name: "compress",
        description: "Collapse a range.\nmore",
        inputSchema: {
          type: "object",
          properties: {
            topic: { type: "string" },
            content: {
              type: "array",
              items: {
                type: "object",
                properties: { startId: { type: "string" }, endId: { type: "string" } },
                required: ["startId", "endId"],
              },
            },
          },
          required: ["topic", "content"],
        },
      },
    ]);
    expect(out).toContain("- compress(topic: string, content: [{startId: string, endId: string}]): Collapse a range.");
    expect(out).toContain("Arguments");
  });

  it("tool index sorts tools by name for a deterministic prompt prefix", () => {
    const a = { name: "alpha", description: "A", inputSchema: {} };
    const b = { name: "beta", description: "B", inputSchema: {} };
    const c = { name: "gamma", description: "G", inputSchema: {} };
    const out1 = renderToolIndex([c, a, b]);
    const out2 = renderToolIndex([b, c, a]);
    expect(out1).toBe(out2);
    expect(out1.indexOf("- alpha:")).toBeLessThan(out1.indexOf("- beta:"));
    expect(out1.indexOf("- beta:")).toBeLessThan(out1.indexOf("- gamma:"));
  });
});
