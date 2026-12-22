import type { LanguageModelV3Message } from "@ai-sdk/provider";
import type { AcpContentBlock } from "../acp/wire";
import { MAX_PROMPT_BYTES } from "../constants";
import { fileNote, isToolMedia, toOutcome, userBlocks } from "./messages";
import { canonicalJson } from "./prompt";

const OPEN = "<conversation-checkpoint>\n";
const CLOSE = "\n</conversation-checkpoint>";
const WRAPPER_BYTES = Buffer.byteLength(OPEN + CLOSE);
const SEPARATOR = "\n\n";
const TOOL_OUTPUT_TIERS = [4_000, 1_000, "omit"] as const;
const TOOL_CALL_INPUT_CAP = 2_000;

type AssistantPart = { kind: "text"; text: string } | { kind: "tool-call"; prefix: string; input: string };

type Entry =
  | { kind: "user"; text: string }
  | { kind: "assistant"; parts: AssistantPart[] }
  | { kind: "tool"; header: string; body: string; rawBytes: number };

function toEntries(messages: LanguageModelV3Message[]): Entry[] {
  const entries: Entry[] = [];
  for (const message of messages) {
    if (message.role === "user") {
      const body = message.content.map((part) => (part.type === "text" ? part.text : fileNote(part))).join("\n");
      if (isToolMedia(message)) {
        entries.push({ kind: "tool", header: "[tool]", body, rawBytes: Buffer.byteLength(body) });
      } else {
        entries.push({ kind: "user", text: `[user]\n${body}` });
      }
    } else if (message.role === "assistant") {
      const parts: AssistantPart[] = [];
      for (const part of message.content) {
        if (part.type === "text") parts.push({ kind: "text", text: part.text });
        else if (part.type === "tool-call") {
          parts.push({
            kind: "tool-call",
            prefix: `[tool-call:${part.toolName} id=${part.toolCallId}] `,
            input: canonicalJson(part.input),
          });
        }
      }
      if (parts.length) entries.push({ kind: "assistant", parts });
    } else if (message.role === "tool") {
      for (const part of message.content) {
        if (part.type !== "tool-result") continue;
        const body = toOutcome(part.output).text;
        entries.push({
          kind: "tool",
          header: `[tool:${part.toolName} id=${part.toolCallId}]`,
          body,
          rawBytes: Buffer.byteLength(body),
        });
      }
    }
  }
  return entries;
}

function renderEntry(entry: Entry): string {
  if (entry.kind === "user") return entry.text;
  if (entry.kind === "tool") return `${entry.header}\n${entry.body}`;
  const lines = entry.parts.map((part) => (part.kind === "tool-call" ? `${part.prefix}${part.input}` : part.text));
  return `[assistant]\n${lines.join("\n")}`;
}

function joinedBytes(items: string[]): number {
  let total = Math.max(0, items.length - 1) * SEPARATOR.length;
  for (const item of items) total += Buffer.byteLength(item);
  return total;
}

function utf8Head(bytes: Buffer, end: number): string {
  if (end <= 0) return "";
  while (end > 0 && (bytes[end]! & 0xc0) === 0x80) end--;
  return bytes.toString("utf8", 0, end);
}

function truncateHeadTail(text: string, maxBytes: number, sep = "\n"): string {
  const total = Buffer.byteLength(text);
  if (total <= maxBytes) return text;
  const bytes = Buffer.from(text);
  const maxMarker = Buffer.byteLength(`${sep}[... ${total} bytes omitted ...]${sep}`);
  if (maxBytes <= maxMarker) return utf8Head(bytes, maxBytes);

  // Reserve the longest possible marker, then count what the UTF-8 cuts actually removed.
  const keep = maxBytes - maxMarker;
  const head = utf8Head(bytes, Math.ceil(keep / 2));
  let start = total - Math.floor(keep / 2);
  while (start < total && (bytes[start]! & 0xc0) === 0x80) start++;
  const omitted = start - Buffer.byteLength(head);
  return `${head}${sep}[... ${omitted} bytes omitted ...]${sep}${bytes.toString("utf8", start)}`;
}

// Each edit yields the one entry that needs re-rendering. Exhaust each tier
// oldest-first before touching the next tier, then shorten tool-call inputs.
function* compactTools(entries: Entry[]) {
  for (const cap of TOOL_OUTPUT_TIERS) {
    for (const [i, entry] of entries.entries()) {
      if (entry.kind !== "tool") continue;
      const body =
        cap === "omit" ? `[tool output omitted: ${entry.rawBytes} bytes]` : truncateHeadTail(entry.body, cap);
      if (Buffer.byteLength(body) >= Buffer.byteLength(entry.body)) continue;
      entry.body = body;
      yield i;
    }
  }
  for (const [i, entry] of entries.entries()) {
    if (entry.kind !== "assistant") continue;
    for (const part of entry.parts) {
      if (part.kind !== "tool-call" || Buffer.byteLength(part.input) <= TOOL_CALL_INPUT_CAP) continue;
      part.input = truncateHeadTail(part.input, TOOL_CALL_INPUT_CAP, " ");
      yield i;
    }
  }
}

function omissionMarker(count: number): string {
  return `[${count} earlier message${count === 1 ? "" : "s"} omitted]`;
}

function packTail(rendered: string[], budget: number, pinnedFirst?: string): string | undefined {
  const head = pinnedFirst === undefined ? [] : [pinnedFirst];
  let used = pinnedFirst === undefined ? 0 : Buffer.byteLength(pinnedFirst) + SEPARATOR.length;
  let start = rendered.length;
  // We already know the whole history doesn't fit, so at least one entry must go.
  while (start > head.length + 1) {
    const itemBytes = Buffer.byteLength(rendered[start - 1]!) + SEPARATOR.length;
    const marker = omissionMarker(start - 1 - head.length);
    if (used + itemBytes + Buffer.byteLength(marker) > budget) break;
    used += itemBytes;
    start--;
  }
  if (start === rendered.length) return undefined;
  return [...head, omissionMarker(start - head.length), ...rendered.slice(start)].join(SEPARATOR);
}

function fitCheckpoint(entries: Entry[], budget: number): string {
  const rendered = entries.map(renderEntry);
  let total = joinedBytes(rendered);
  if (total <= budget) return rendered.join(SEPARATOR);
  for (const i of compactTools(entries)) {
    const next = renderEntry(entries[i]!);
    total += Buffer.byteLength(next) - Buffer.byteLength(rendered[i]!);
    rendered[i] = next;
    if (total <= budget) return rendered.join(SEPARATOR);
  }

  const canPinFirst =
    entries.length > 1 && entries[0]?.kind === "user" && Buffer.byteLength(rendered[0]!) <= budget / 4;
  const pinned = canPinFirst ? packTail(rendered, budget, rendered[0]) : undefined;
  const packed = pinned ?? packTail(rendered, budget);
  if (packed) return packed;

  const last = rendered.at(-1) ?? "";
  const fallback = rendered.length > 1 ? `${omissionMarker(rendered.length - 1)}${SEPARATOR}${last}` : last;
  return truncateHeadTail(fallback, budget);
}

export function renderCheckpoint(messages: LanguageModelV3Message[], maxBytes: number = MAX_PROMPT_BYTES): string {
  const entries = toEntries(messages);
  const budget = maxBytes - WRAPPER_BYTES;
  if (budget < 0) {
    const checkpoint = `${OPEN}${entries.map(renderEntry).join(SEPARATOR)}${CLOSE}`;
    return utf8Head(Buffer.from(checkpoint), maxBytes);
  }
  return `${OPEN}${fitCheckpoint(entries, budget)}${CLOSE}`;
}

// Preserve the latest user message as native blocks. Only text uses the checkpoint budget.
export function historyBlocks(messages: LanguageModelV3Message[], maxBytes: number): AcpContentBlock[] {
  const last = messages.at(-1);
  if (last?.role !== "user") return [{ type: "text", text: renderCheckpoint(messages, maxBytes) }];
  const trailing = userBlocks(last);
  if (messages.length === 1) return trailing;
  const textBytes = joinedBytes(trailing.filter((block) => block.type === "text").map((block) => block.text));
  const budget = maxBytes - textBytes - (textBytes > 0 ? SEPARATOR.length : 0);
  if (budget < WRAPPER_BYTES) return trailing;
  return [{ type: "text", text: renderCheckpoint(messages.slice(0, -1), budget) }, ...trailing];
}
