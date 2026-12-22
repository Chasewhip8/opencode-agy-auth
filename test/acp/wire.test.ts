import { describe, expect, it } from "vitest";
import { fitPromptBlocks } from "../../packages/opencode/acp/wire";

describe("fitPromptBlocks", () => {
  const image = { type: "image" as const, data: "AQID", mimeType: "image/png" };
  const text = { type: "text" as const, text: "hi" };

  it("keeps images when the agent reports no prompt capabilities", () => {
    expect(fitPromptBlocks([text, image], undefined)).toEqual([text, image]);
  });

  it("drops images only when the agent explicitly disables them", () => {
    expect(fitPromptBlocks([image], { image: false })).toEqual([
      { type: "text", text: "[image omitted: image/png not supported by this agy version]" },
    ]);
    expect(fitPromptBlocks([image], { audio: true })).toEqual([image]);
  });
});
