import type { LanguageModelV3Message, LanguageModelV3ToolResultOutput } from "@ai-sdk/provider";
import { hashMessage } from "../../packages/opencode/session/prompt";
import type { SessionRecord } from "../../packages/opencode/session/record";

export const sys: LanguageModelV3Message = { role: "system", content: "SYSTEM" };
export const user = (text: string): LanguageModelV3Message => ({
  role: "user",
  content: [{ type: "text", text }],
});
export const asst = (text: string): LanguageModelV3Message => ({
  role: "assistant",
  content: [{ type: "text", text }],
});
export const toolMsg = (id: string, name: string, output: LanguageModelV3ToolResultOutput): LanguageModelV3Message => ({
  role: "tool",
  content: [{ type: "tool-result", toolCallId: id, toolName: name, output }],
});

export function rec(messages: LanguageModelV3Message[], overrides: Partial<SessionRecord> = {}): SessionRecord {
  return {
    agySessionId: "s1",
    fingerprint: "fp",
    messageHashes: messages.map(hashMessage),
    interrupted: false,
    updatedAt: Date.now(),
    ...overrides,
  };
}
