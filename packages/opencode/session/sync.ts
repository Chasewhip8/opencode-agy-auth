import type { LanguageModelV3Message, LanguageModelV3Prompt } from "@ai-sdk/provider";
import type { AcpContentBlock } from "../acp/wire";
import type { ToolResult } from "../bridge/pending";
import { MAX_PROMPT_BYTES } from "../constants";
import { historyBlocks, renderCheckpoint } from "./checkpoint";
import { isToolMedia, toolStep, userBlocks } from "./messages";
import { matchesPrefix } from "./prompt";
import type { SessionRecord } from "./record";

export type SyncDecision =
  | { kind: "fresh" | "catch-up" | "changed"; blocks: AcpContentBlock[] }
  | {
      kind: "continue";
      blocks: AcpContentBlock[];
      toolResults: ToolResult[];
      abortedBlocks?: AcpContentBlock[];
    };

function matchesHistory(record: SessionRecord, messages: LanguageModelV3Message[], fingerprint: string): boolean {
  if (record.fingerprint !== fingerprint || !matchesPrefix(record.messageHashes, messages)) return false;
  if (!record.interrupted || !record.submittedHashes) return true;
  // agy may have seen a later prompt than the last committed tool step.
  return record.submittedHashes.length > 0 && matchesPrefix(record.submittedHashes, messages);
}

export function canResumeSession(
  record: SessionRecord | undefined,
  prompt: LanguageModelV3Prompt,
  fingerprint: string,
): boolean {
  if (!record || record.messageHashes.length === 0) return false;
  const messages = prompt.filter((message) => message.role !== "system");
  if (!matchesHistory(record, messages, fingerprint)) return false;
  if (record.interrupted) return record.submittedHashes !== undefined && messages.length > record.messageHashes.length;
  if (record.pendingTurn) return record.deliveredCount !== undefined && messages.length > record.deliveredCount;
  return true;
}

export function trailingUserStartIndex(prompt: LanguageModelV3Prompt): number | undefined {
  const messages = prompt.filter((message) => message.role !== "system");
  let start = messages.length;
  while (start > 0) {
    const message = messages[start - 1]!;
    if (message.role !== "user" || isToolMedia(message)) break;
    start--;
  }
  return start < messages.length ? start : undefined;
}

// A clean session already contains the assistant's replies to the committed prompt.
function unseenTail(messages: LanguageModelV3Message[], start: number) {
  while (messages[start]?.role === "assistant") start++;
  return messages.slice(start);
}

export function decideSync(
  record: SessionRecord | undefined,
  prompt: LanguageModelV3Prompt,
  fingerprint: string,
  { maxBytes = MAX_PROMPT_BYTES, recoverPendingTurn = false }: { maxBytes?: number; recoverPendingTurn?: boolean } = {},
): SyncDecision {
  const messages = prompt.filter((message) => message.role !== "system");
  if (!record) return { kind: "fresh", blocks: historyBlocks(messages, maxBytes) };
  if (!matchesHistory(record, messages, fingerprint)) {
    return { kind: "changed", blocks: historyBlocks(messages, maxBytes) };
  }

  if (recoverPendingTurn && record.pendingTurn) {
    // Older records lack a delivery boundary. Replay rather than dropping deferred input.
    if (typeof record.deliveredCount !== "number") {
      return { kind: "changed", blocks: historyBlocks(messages, maxBytes) };
    }
    return { kind: "catch-up", blocks: historyBlocks(messages.slice(record.deliveredCount), maxBytes) };
  }

  const committed = record.messageHashes.length;
  if (record.interrupted) {
    const text = renderCheckpoint(messages.slice(committed), maxBytes);
    return { kind: "catch-up", blocks: [{ type: "text", text }] };
  }

  const tail = unseenTail(messages, committed);
  const first = tail[0];
  if (!first) return { kind: "continue", blocks: [], toolResults: [] };
  if (first.role === "user" && tail.length === 1) {
    return { kind: "continue", blocks: userBlocks(first), toolResults: [] };
  }
  if (first.role === "tool") {
    const step = toolStep(tail);
    if (step) {
      return {
        kind: "continue",
        blocks: step.blocks,
        toolResults: step.toolResults,
        ...(step.aborted && { abortedBlocks: historyBlocks(tail, maxBytes) }),
      };
    }
  }
  return { kind: "catch-up", blocks: historyBlocks(tail, maxBytes) };
}

export function decideForkDelta(
  record: SessionRecord | undefined,
  prompt: LanguageModelV3Prompt,
  maxBytes: number = MAX_PROMPT_BYTES,
): AcpContentBlock[] | undefined {
  if (!record || record.interrupted || record.pendingTurn || record.messageHashes.length === 0) return undefined;
  const messages = prompt.filter((message) => message.role !== "system");
  if (!matchesPrefix(record.messageHashes, messages)) return undefined;
  const tail = unseenTail(messages, record.messageHashes.length);
  const blocks = tail.every((message) => message.role === "user")
    ? tail.flatMap(userBlocks)
    : historyBlocks(tail, maxBytes);
  return blocks.some((block) => block.type !== "text" || block.text.trim() !== "") ? blocks : undefined;
}
