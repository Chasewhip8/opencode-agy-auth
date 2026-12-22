import type { SessionRequestMessage } from "@opencode/plugin/effect/session";
import { Schema } from "effect";
import { AGY_ACP_PROVIDER_ID } from "../constants";

type ToolResult = Extract<SessionRequestMessage, { role: "tool" }>["content"][number];
const aborted = Schema.is(Schema.Struct({ error: Schema.Struct({ type: Schema.Literal("aborted") }) }));

// Preserve failure semantics before the AI SDK flattens tool errors to text.
export function flagContextToolErrors(messages: readonly SessionRequestMessage[]): SessionRequestMessage[] {
  return messages.map((message) => {
    if (message.role !== "tool" && message.role !== "assistant") return message;
    let changed = false;
    function flag(part: ToolResult): ToolResult {
      if (part.result?.type !== "error") return part;
      changed = true;
      const meta = part.native ?? part.providerMetadata;
      const metadata = {
        ...meta,
        [AGY_ACP_PROVIDER_ID]: {
          ...meta?.[AGY_ACP_PROVIDER_ID],
          toolError: true,
          toolAborted: aborted(part.result.value),
        },
      };
      return part.native ? { ...part, native: metadata } : { ...part, providerMetadata: metadata };
    }
    if (message.role === "tool") {
      const content = message.content.map(flag);
      return changed ? { ...message, content } : message;
    }
    const content = message.content.map((part) => (part.type === "tool-result" ? flag(part) : part));
    return changed ? { ...message, content } : message;
  });
}
