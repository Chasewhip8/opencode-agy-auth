import { describe, expect, it } from "vitest";
import { catalogModels, previousModelSystems } from "../../packages/opencode/provider/variants";

describe("thinking levels", () => {
  it.each([
    { levels: ["high", "xhigh", "low", "medium"], expected: "high" },
    { levels: ["xhigh", "low", "medium"], expected: "medium" },
    { levels: ["xhigh", "low"], expected: "low" },
    { levels: ["xhigh"], expected: "xhigh" },
  ])("prefers $expected for $levels regardless of discovery order", ({ levels, expected }) => {
    const catalog = catalogModels(levels.map((level) => ({ modelId: `gemini-neon-${level}` })));
    expect([...catalog.keys()]).toEqual(["gemini-neon"]);
    const thinking = catalog.get("gemini-neon")?.thinking;
    expect(thinking?.preferred.model.modelId).toBe(`gemini-neon-${expected}`);
    expect(thinking?.levels.map(({ id }) => id)).toEqual(
      ["low", "medium", "high", "xhigh"].filter((level) => levels.includes(level)),
    );
  });

  it("leaves arbitrary suffixes, unsupported families and real base IDs alone", () => {
    const models = [
      { modelId: "gemini-pro-orchestrator-neon", name: "Orchestrator (Neon)" },
      { modelId: "gemini-highway-preview" },
      { modelId: "other-high" },
      { modelId: "gemini-pro-high" },
      { modelId: "gemini-pro" },
      { modelId: "claude-opus-low" },
      { modelId: "claude-opus", hidden: true },
    ];
    expect([...catalogModels(models).values()]).toEqual(models);
  });

  it("never synthesizes a selectable family entirely from retired IDs", () => {
    const retired = [
      { modelId: "gemini-pro-low", hidden: true },
      { modelId: "gemini-pro-high", hidden: true },
    ];
    expect([...catalogModels(retired).values()]).toEqual(retired);
  });

  it("strips only the chosen level's matching display suffix", () => {
    const catalog = catalogModels([
      { modelId: "gemini-neon-xhigh", name: "Gemini Neon (XHigh)" },
      { modelId: "claude-sonnet-low", name: "Sonnet (Preview)" },
    ]);
    expect(catalog.get("gemini-neon")?.name).toBe("Gemini Neon");
    expect(catalog.get("claude-sonnet")?.name).toBe("Sonnet (Preview)");
  });
});

describe("pre-variant session identity", () => {
  const catalog = catalogModels([
    { modelId: "gemini-neon-high", name: "Gemini Neon (High)" },
    { modelId: "gemini-neon-low" },
    { modelId: "standalone" },
  ]);
  const grouped = catalog.get("gemini-neon")!;
  const system =
    "Keep this.\n\n# Your Model\n- Name: Gemini Neon\n- Provider ID: google-agy-acp\n- Model ID: gemini-neon\n\nAnd this.";

  it("offers exact concrete identity substitutions without altering unrelated instructions", () => {
    expect([...previousModelSystems(system, grouped)]).toEqual([
      "Keep this.\n\n# Your Model\n- Name: gemini-neon-low\n- Provider ID: google-agy-acp\n- Model ID: gemini-neon-low\n\nAnd this.",
      "Keep this.\n\n# Your Model\n- Name: Gemini Neon (High)\n- Provider ID: google-agy-acp\n- Model ID: gemini-neon-high\n\nAnd this.",
    ]);
  });

  it("does not reinterpret another provider's prompt or a plain model", () => {
    expect([...previousModelSystems(system.replace("google-agy-acp", "other"), grouped)]).toEqual([]);
    expect([...previousModelSystems(system, catalog.get("standalone")!)]).toEqual([]);
  });
});
