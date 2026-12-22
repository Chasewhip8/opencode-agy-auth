import { createHash } from "node:crypto";
import type {
  LanguageModelV3FilePart,
  LanguageModelV3Message,
  LanguageModelV3Prompt,
  LanguageModelV3ToolResultOutput,
  LanguageModelV3ToolResultPart,
} from "@ai-sdk/provider";
import { type Effect, Schema } from "effect";
import { AGY_ACP_PROVIDER_ID, BRIDGE_SERVER_NAME, BRIDGE_TOOL_NAME, MAX_PROMPT_BYTES } from "./constants";
import type { BridgeToolDef, ToolImage, ToolOutcome } from "./mcp-bridge";
import { toolSignature } from "./tool-signature";
import type { AcpContentBlock } from "./process";

const Hashes = Schema.mutable(Schema.Array(Schema.String));
export const SessionRecord = Schema.Struct({
  agySessionId: Schema.NonEmptyString,
  fingerprint: Schema.String,
  authKey: Schema.optionalKey(Schema.String),
  messageHashes: Hashes,
  interrupted: Schema.Boolean,
  submittedHashes: Schema.optionalKey(Hashes),
  pendingTurn: Schema.optionalKey(Schema.Boolean),
  deliveredCount: Schema.optionalKey(Schema.Int.check(Schema.isGreaterThanOrEqualTo(0))),
  updatedAt: Schema.Finite,
}).check(Schema.makeFilter(({ interrupted, pendingTurn, deliveredCount, messageHashes }) =>
  pendingTurn
    ? !interrupted && (deliveredCount === undefined || deliveredCount <= messageHashes.length)
    : deliveredCount === undefined,
));
export type SessionRecord = typeof SessionRecord.Type;

export function interruptRecord(
  agySessionId: string,
  fingerprint: string,
  previous: SessionRecord | undefined,
  submittedHashes?: string[],
): SessionRecord {
  const messageHashes = previous?.messageHashes ?? [];
  // Deferred input lives only in the warm process. A restart must replay it.
  const hasUnsentInput = previous?.deliveredCount !== undefined && previous.deliveredCount < messageHashes.length;
  return {
    agySessionId,
    fingerprint,
    ...(previous?.authKey !== undefined && { authKey: previous.authKey }),
    messageHashes,
    interrupted: true,
    ...(!hasUnsentInput && submittedHashes?.length && { submittedHashes }),
    updatedAt: Date.now(),
  };
}

export const SESSION_MAX_AGE_MS = 30 * 24 * 60 * 60 * 1000;

export interface SessionStoreLike {
  get(id: string): Effect.Effect<SessionRecord | undefined, Error>;
  set(id: string, record: SessionRecord): Effect.Effect<void, Error>;
  delete(id: string): Effect.Effect<void, Error>;
}

function toCanonical(v: unknown): unknown {
  if (v instanceof Uint8Array) return Buffer.from(v).toString("base64");
  if (v instanceof URL) return v.toString();
  if (Array.isArray(v)) return v.map(toCanonical);
  if (v && typeof v === "object") {
    const out: Record<string, unknown> = {};
    for (const key of Object.keys(v).sort()) {
      if (key === "providerOptions") continue;
      const val = (v as Record<string, unknown>)[key];
      if (val === undefined) continue;
      out[key] = toCanonical(val);
    }
    return out;
  }
  return v;
}

function canonicalJson(v: unknown): string {
  return JSON.stringify(toCanonical(v));
}

function sha256(s: string): string {
  return createHash("sha256").update(s).digest("hex");
}

function visibleContent(content: LanguageModelV3Message["content"]): unknown {
  if (!Array.isArray(content)) return content;
  const out: unknown[] = [];
  let pendingText = "";
  const flushText = (): void => {
    if (pendingText.length > 0) {
      out.push({ type: "text", text: pendingText });
      pendingText = "";
    }
  };
  for (const part of content) {
    if (part.type === "reasoning") continue;
    if (part.type === "text") {
      pendingText += part.text;
      continue;
    }
    flushText();
    out.push(toCanonical(part));
  }
  flushText();
  return out;
}

export function hashMessage(m: LanguageModelV3Message): string {
  return sha256(canonicalJson({ role: m.role, content: visibleContent(m.content) }));
}

function matchesPrefix(hashes: string[], messages: LanguageModelV3Message[]): boolean {
  return hashes.length <= messages.length && hashes.every((hash, i) => {
    const message = messages[i]!;
    if (hashMessage(message) === hash) return true;
    // 1.6.1 included reasoning and text boundaries.
    return sha256(canonicalJson({ role: message.role, content: message.content })) === hash;
  });
}

function matchesHistory(record: SessionRecord, messages: LanguageModelV3Message[], fingerprint: string): boolean {
  if (record.fingerprint !== fingerprint || !matchesPrefix(record.messageHashes, messages)) return false;
  if (!record.interrupted || !record.submittedHashes) return true;
  // agy may have seen a later prompt than the last committed tool step.
  return record.submittedHashes.length > 0 && matchesPrefix(record.submittedHashes, messages);
}

function sortTools(tools: BridgeToolDef[]): BridgeToolDef[] {
  return [...tools].sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
}

export function fingerprintOf(
  system: string,
  tools: BridgeToolDef[],
  auth: { method: string; identity: string },
  cwd?: string,
): string {
  return sha256(
    canonicalJson({
      system,
      tools: sortTools(tools),
      authMethod: auth.method,
      authIdentity: auth.identity,
      cwd,
    }),
  );
}

export function renderToolIndex(tools: BridgeToolDef[]): string {
  if (tools.length === 0) return "";
  const lines = sortTools(tools).map((t) => {
    const first = (t.description ?? "").split("\n")[0]?.trim() ?? "";
    const sig = toolSignature(t);
    return first ? `- ${sig}: ${first}` : `- ${sig}`;
  });
  return [
    `OpenCode tools are available through the ${BRIDGE_TOOL_NAME} built-in with ServerName ${BRIDGE_SERVER_NAME}. ` +
      "Pass the tool arguments in Arguments, following each signature below (? marks optional; [T] is an array of T). " +
      `Read files with the OpenCode read tool through ${BRIDGE_TOOL_NAME}; agy built-in read_file is disabled. ` +
      "Available tools:",
    ...lines,
  ].join("\n");
}

function fileNote(p: { filename?: string; mediaType: string }): string {
  return `[file omitted: ${p.filename ?? p.mediaType ?? "attachment"}]`;
}

function base64Of(data: unknown): string {
  return data instanceof Uint8Array ? Buffer.from(data).toString("base64") : String(data);
}

// agy requires a URI even for inline blobs.
function attachmentUri(p: LanguageModelV3FilePart): string {
  const name = typeof p.filename === "string" && p.filename.trim() !== "" ? p.filename.trim() : "attachment";
  return `file:///attachments/${encodeURIComponent(name)}`;
}

function fileBlock(p: LanguageModelV3FilePart): AcpContentBlock {
  const mediaType: string = typeof p.mediaType === "string" ? p.mediaType : "";
  const kind = mediaType.startsWith("image/")
    ? "image"
    : mediaType.startsWith("audio/")
      ? "audio"
      : mediaType.startsWith("video/") || mediaType === "application/pdf"
        ? "resource"
        : undefined;
  if (!kind) return { type: "text", text: fileNote(p) };
  if (p.data instanceof URL) return { type: "text", text: `[${kind === "resource" ? "file" : kind} url: ${p.data.toString()}]` };
  const data = base64Of(p.data);
  if (kind === "resource") return { type: "resource", resource: { uri: attachmentUri(p), mimeType: mediaType, blob: data } };
  return { type: kind, data, mimeType: mediaType };
}

const TOOL_MEDIA_PREFIX = "Attached media from tool result:";

export function isToolMedia(m: LanguageModelV3Message): boolean {
  if (m.role !== "user") return false;
  const parts = m.content;
  if (parts.length <= 1) return false;
  const first = parts[0]!;
  if (first.type !== "text" || first.text !== TOOL_MEDIA_PREFIX) return false;
  return parts.slice(1).every((p) => p.type === "file");
}

function userBlocks(m: LanguageModelV3Message): AcpContentBlock[] {
  if (m.role !== "user") return [];
  const out: AcpContentBlock[] = [];
  for (const p of m.content) {
    if (p.type === "text") out.push({ type: "text", text: p.text });
    else if (p.type === "file") {
      const block = fileBlock(p);
      const name = typeof p.filename === "string" ? p.filename.trim() : "";
      if (name !== "" && (block.type === "image" || block.type === "audio")) {
        out.push({ type: "text", text: `Attached ${block.type}: ${name}` });
      }
      out.push(block);
    }
  }
  return out;
}

function toolResultFlags(part: LanguageModelV3ToolResultPart): { failed: boolean; aborted: boolean } {
  const flags = part.providerOptions?.[AGY_ACP_PROVIDER_ID];
  return {
    failed: flags?.toolError === true,
    aborted: flags?.toolAborted === true,
  };
}

function toOutcome(output: LanguageModelV3ToolResultOutput, failed = false): ToolOutcome {
  switch (output.type) {
    case "text":
      return { text: output.value, isError: failed };
    case "json":
      return { text: JSON.stringify(output.value), isError: failed };
    case "error-text":
      return { text: output.value, isError: true };
    case "error-json":
      return { text: JSON.stringify(output.value), isError: true };
    case "execution-denied":
      return { text: output.reason ?? "Execution denied", isError: true };
    case "content":
      return contentOutcome(output.value, failed);
  }
}

type ToolContentPart = Extract<LanguageModelV3ToolResultOutput, { type: "content" }>["value"][number];
// Older tool results can retain the AI SDK's pre-v3 "media" tag in history.
type LegacyMedia = { type: "media"; mediaType: string; data: string; filename?: string };

function contentOutcome(parts: (ToolContentPart | LegacyMedia)[], failed = false): ToolOutcome {
  const lines: string[] = [];
  const images: ToolImage[] = [];
  for (const p of parts) {
    const inline = p.type === "image-data" || p.type === "media" || p.type === "file-data";
    if (p.type === "text") lines.push(p.text);
    else if (inline && typeof p.mediaType === "string" && p.mediaType.startsWith("image/"))
      images.push({ data: String(p.data), mimeType: p.mediaType });
    else if (inline) lines.push(fileNote(p));
    else if (p.type === "image-url") lines.push(`[image url: ${p.url}]`);
    else lines.push(`[${p.type}]`);
  }
  return { text: lines.join("\n"), isError: failed, ...(images.length ? { images } : {}) };
}

const CHECKPOINT_OPEN = "<conversation-checkpoint>\n";
const CHECKPOINT_CLOSE = "\n</conversation-checkpoint>";
const ENTRY_SEP = "\n\n";
const CHECKPOINT_WRAPPER_BYTES = Buffer.byteLength(CHECKPOINT_OPEN + CHECKPOINT_CLOSE, "utf8");
const TOOL_OUTPUT_TIERS = [4_000, 1_000, "omit"] as const;
const TOOL_CALL_INPUT_CAP = 2_000;

type AssistantPart =
  | { kind: "text"; text: string }
  | { kind: "tool-call"; prefix: string; input: string };

type CheckpointEntry =
  | { kind: "user"; text: string }
  | { kind: "assistant"; parts: AssistantPart[] }
  | { kind: "tool"; header: string; body: string; rawBytes: number };

function byteLen(s: string): number {
  return Buffer.byteLength(s, "utf8");
}

function sliceHeadUtf8(s: string, maxBytes: number): string {
  if (maxBytes <= 0) return "";
  const buf = Buffer.from(s, "utf8");
  if (buf.length <= maxBytes) return s;
  let end = maxBytes;
  while (end > 0 && (buf[end]! & 0xc0) === 0x80) end--;
  return buf.subarray(0, end).toString("utf8");
}

function sliceTailUtf8(s: string, maxBytes: number): string {
  if (maxBytes <= 0) return "";
  const buf = Buffer.from(s, "utf8");
  if (buf.length <= maxBytes) return s;
  let start = buf.length - maxBytes;
  while (start < buf.length && (buf[start]! & 0xc0) === 0x80) start++;
  return buf.subarray(start).toString("utf8");
}

function truncateHeadTail(text: string, maxBytes: number, sep = "\n"): string {
  const total = byteLen(text);
  if (total <= maxBytes) return text;
  const maxMarker = byteLen(`${sep}[... ${total} bytes omitted ...]${sep}`);
  if (maxBytes <= maxMarker) return sliceHeadUtf8(text, maxBytes);
  const keep = maxBytes - maxMarker;
  const headBytes = Math.ceil(keep / 2);
  const tailBytes = keep - headBytes;
  const head = sliceHeadUtf8(text, headBytes);
  const tail = sliceTailUtf8(text, tailBytes);
  const omitted = total - byteLen(head) - byteLen(tail);
  return `${head}${sep}[... ${omitted} bytes omitted ...]${sep}${tail}`;
}

function toEntries(messages: LanguageModelV3Message[]): CheckpointEntry[] {
  const entries: CheckpointEntry[] = [];
  for (const m of messages) {
    if (m.role === "system") continue;
    if (m.role === "user") {
      const body = m.content
        .map((p) => (p.type === "text" ? p.text : fileNote(p)))
        .join("\n");
      if (isToolMedia(m)) {
        entries.push({ kind: "tool", header: "[tool]", body, rawBytes: byteLen(body) });
      } else {
        entries.push({ kind: "user", text: `[user]\n${body}` });
      }
    } else if (m.role === "assistant") {
      const parts: AssistantPart[] = [];
      for (const p of m.content) {
        if (p.type === "text") parts.push({ kind: "text", text: p.text });
        else if (p.type === "tool-call") {
          parts.push({
            kind: "tool-call",
            prefix: `[tool-call:${p.toolName} id=${p.toolCallId}] `,
            input: canonicalJson(p.input),
          });
        }
      }
      if (parts.length > 0) entries.push({ kind: "assistant", parts });
    } else if (m.role === "tool") {
      for (const p of m.content) {
        if (p.type !== "tool-result") continue;
        const body = toOutcome(p.output).text;
        entries.push({
          kind: "tool",
          header: `[tool:${p.toolName} id=${p.toolCallId}]`,
          body,
          rawBytes: byteLen(body),
        });
      }
    }
  }
  return entries;
}

function renderEntry(e: CheckpointEntry): string {
  if (e.kind === "user") return e.text;
  if (e.kind === "tool") return `${e.header}\n${e.body}`;
  const lines = e.parts.map((p) => (p.kind === "tool-call" ? `${p.prefix}${p.input}` : p.text));
  return `[assistant]\n${lines.join("\n")}`;
}

function joinedBytes(items: string[]): number {
  if (items.length === 0) return 0;
  let total = (items.length - 1) * ENTRY_SEP.length;
  for (const s of items) total += byteLen(s);
  return total;
}

function omissionMarker(count: number): string {
  return `[${count} earlier message${count === 1 ? "" : "s"} omitted]`;
}

function packTail(rendered: string[], budget: number, pinnedFirst?: string): string[] | undefined {
  const start = pinnedFirst === undefined ? 0 : 1;
  const maxDropped = rendered.length - start;
  const sep = ENTRY_SEP.length;
  const head = pinnedFirst !== undefined ? [pinnedFirst] : [];
  const baseBytes = pinnedFirst !== undefined ? byteLen(pinnedFirst) + sep : 0;

  const tail: string[] = [];
  let tailBytes = 0;
  for (let i = rendered.length - 1; i >= start; i--) {
    const item = rendered[i]!;
    const itemBytes = byteLen(item);
    const dropped = i - start;
    const markerBytes = dropped > 0 ? byteLen(omissionMarker(dropped)) + sep : 0;
    const nextTailBytes = tailBytes + itemBytes + (tail.length > 0 ? sep : 0);
    if (baseBytes + markerBytes + nextTailBytes > budget) break;
    tail.push(item);
    tailBytes = nextTailBytes;
  }
  if (tail.length === 0) return undefined;
  tail.reverse();
  return [...head, omissionMarker(maxDropped - tail.length), ...tail];
}

function* compactToolsOldestFirst(entries: CheckpointEntry[]) {
  for (const cap of TOOL_OUTPUT_TIERS) {
    for (const [i, entry] of entries.entries()) {
      if (entry.kind !== "tool") continue;
      const body = cap === "omit"
        ? `[tool output omitted: ${entry.rawBytes} bytes]`
        : truncateHeadTail(entry.body, cap);
      if (byteLen(body) >= byteLen(entry.body)) continue;
      entry.body = body;
      yield i;
    }
  }
  for (const [i, entry] of entries.entries()) {
    if (entry.kind !== "assistant") continue;
    for (const part of entry.parts) {
      if (part.kind !== "tool-call" || byteLen(part.input) <= TOOL_CALL_INPUT_CAP) continue;
      part.input = truncateHeadTail(part.input, TOOL_CALL_INPUT_CAP, " ");
      yield i;
    }
  }
}

function fitCheckpoint(entries: CheckpointEntry[], budget: number): string {
  const rendered = entries.map(renderEntry);
  let total = joinedBytes(rendered);
  if (total <= budget) return rendered.join(ENTRY_SEP);
  for (const i of compactToolsOldestFirst(entries)) {
    const next = renderEntry(entries[i]!);
    total += byteLen(next) - byteLen(rendered[i]!);
    rendered[i] = next;
    if (total <= budget) return rendered.join(ENTRY_SEP);
  }

  const canPinFirst = entries.length > 1 && entries[0]?.kind === "user" && byteLen(rendered[0]!) <= budget / 4;
  const pinned = canPinFirst ? packTail(rendered, budget, rendered[0]) : undefined;
  const packed = pinned ?? packTail(rendered, budget);
  if (packed) return packed.join(ENTRY_SEP);

  const last = rendered.at(-1) ?? "";
  const fallback = rendered.length > 1 ? `${omissionMarker(rendered.length - 1)}${ENTRY_SEP}${last}` : last;
  return truncateHeadTail(fallback, budget);
}

export function renderCheckpoint(messages: LanguageModelV3Message[], maxBytes: number = MAX_PROMPT_BYTES): string {
  const entries = toEntries(messages);
  const budget = maxBytes - CHECKPOINT_WRAPPER_BYTES;
  const body = budget < 0 ? entries.map(renderEntry).join(ENTRY_SEP) : fitCheckpoint(entries, budget);
  const checkpoint = `${CHECKPOINT_OPEN}${body}${CHECKPOINT_CLOSE}`;
  return budget < 0 ? sliceHeadUtf8(checkpoint, maxBytes) : checkpoint;
}

export type SyncDecision =
  | { kind: "fresh" | "catch-up" | "changed"; blocks: AcpContentBlock[] }
  | {
      kind: "continue";
      blocks: AcpContentBlock[];
      toolResults: Array<{ toolCallId: string; outcome: ToolOutcome }>;
      abortedBlocks?: AcpContentBlock[];
    };

export function trailingUserStartIndex(prompt: LanguageModelV3Prompt): number | undefined {
  const msgs = prompt.filter((m) => m.role !== "system");
  let i = msgs.length;
  while (i > 0 && msgs[i - 1]!.role === "user" && !isToolMedia(msgs[i - 1]!)) i--;
  return i < msgs.length ? i : undefined;
}

function textBlocksBytes(blocks: AcpContentBlock[]): number {
  let total = 0;
  let count = 0;
  for (const b of blocks) {
    if (b.type !== "text") continue;
    total += byteLen(b.text) + (count > 0 ? ENTRY_SEP.length : 0);
    count++;
  }
  return total;
}

function historyBlocks(msgs: LanguageModelV3Message[], maxBytes: number = MAX_PROMPT_BYTES): AcpContentBlock[] {
  const last = msgs[msgs.length - 1];
  if (msgs.length === 1 && last?.role === "user") return userBlocks(last);
  if (last?.role === "user") {
    const trailing = userBlocks(last);
    const trailingBytes = textBlocksBytes(trailing);
    const sep = trailingBytes > 0 ? ENTRY_SEP.length : 0;
    const checkpointBudget = maxBytes - trailingBytes - sep;
    if (checkpointBudget < CHECKPOINT_WRAPPER_BYTES) return trailing;
    return [{ type: "text", text: renderCheckpoint(msgs.slice(0, -1), checkpointBudget) }, ...trailing];
  }
  return [{ type: "text", text: renderCheckpoint(msgs, maxBytes) }];
}

function foldToolMedia(outcome: ToolOutcome, media: LanguageModelV3Message): ToolOutcome {
  if (media.role !== "user") return outcome;
  const extraText: string[] = [];
  const extraImages: ToolImage[] = [];
  for (const p of media.content.slice(1)) {
    if (p.type !== "file") continue;
    const mediaType = typeof p.mediaType === "string" ? p.mediaType : "";
    if (p.data instanceof URL) {
      const label = mediaType.startsWith("image/") ? "image" : mediaType.startsWith("audio/") ? "audio" : "file";
      extraText.push(`[${label} url: ${p.data.toString()}]`);
    } else if (mediaType.startsWith("image/")) {
      extraImages.push({ data: base64Of(p.data), mimeType: mediaType });
    } else {
      extraText.push(fileNote(p));
    }
  }
  const text =
    extraText.length === 0
      ? outcome.text
      : outcome.text
        ? `${outcome.text}\n${extraText.join("\n")}`
        : extraText.join("\n");
  const images = extraImages.length > 0 ? [...(outcome.images ?? []), ...extraImages] : outcome.images;
  return { text, isError: outcome.isError, ...(images?.length ? { images } : {}) };
}

function toolResultsOf(msgs: LanguageModelV3Message[]) {
  const results: Array<{ toolCallId: string; outcome: ToolOutcome }> = [];
  let aborted = false;
  for (const m of msgs) {
    if (m.role !== "tool") continue;
    for (const p of m.content) {
      if (p.type === "tool-result") {
        const flags = toolResultFlags(p);
        if (flags.aborted) aborted = true;
        results.push({ toolCallId: p.toolCallId, outcome: toOutcome(p.output, flags.failed) });
      }
    }
  }
  return { results, aborted };
}

export function canResumeSession(
  record: SessionRecord | undefined,
  prompt: LanguageModelV3Prompt,
  fingerprint: string,
): boolean {
  if (!record || record.messageHashes.length === 0) return false;
  const msgs = prompt.filter((m) => m.role !== "system");
  if (!matchesHistory(record, msgs, fingerprint)) return false;
  if (record.interrupted) return record.submittedHashes !== undefined && msgs.length > record.messageHashes.length;
  if (record.pendingTurn) return record.deliveredCount !== undefined && msgs.length > record.deliveredCount;
  return true;
}

function skipAssistantReplies(messages: LanguageModelV3Message[]) {
  let start = 0;
  while (messages[start]?.role === "assistant") start++;
  return messages.slice(start);
}

export function decideSync(
  record: SessionRecord | undefined,
  prompt: LanguageModelV3Prompt,
  fingerprint: string,
  maxBytes: number = MAX_PROMPT_BYTES,
  options?: { recoverPendingTurn?: boolean },
): SyncDecision {
  const msgs = prompt.filter((m) => m.role !== "system");
  if (!record) return { kind: "fresh", blocks: historyBlocks(msgs, maxBytes) };

  const hashes = record.messageHashes;
  if (!matchesHistory(record, msgs, fingerprint)) {
    return { kind: "changed", blocks: historyBlocks(msgs, maxBytes) };
  }

  if (options?.recoverPendingTurn && record.pendingTurn) {
    if (typeof record.deliveredCount !== "number") {
      return { kind: "changed", blocks: historyBlocks(msgs, maxBytes) };
    }
    return { kind: "catch-up", blocks: historyBlocks(msgs.slice(record.deliveredCount), maxBytes) };
  }

  const afterPrefix = msgs.slice(hashes.length);
  if (record.interrupted) {
    return { kind: "catch-up", blocks: [{ type: "text", text: renderCheckpoint(afterPrefix, maxBytes) }] };
  }

  const tail = skipAssistantReplies(afterPrefix);

  if (tail.length === 0) return { kind: "continue", blocks: [], toolResults: [] };
  if (tail.length === 1 && tail[0]!.role === "user") {
    return { kind: "continue", blocks: userBlocks(tail[0]!), toolResults: [] };
  }
  let toolEnd = 0;
  while (toolEnd < tail.length && tail[toolEnd]!.role === "tool") toolEnd++;
  if (toolEnd > 0) {
    const { results, aborted } = toolResultsOf(tail.slice(0, toolEnd));
    let next = toolEnd;
    if (results.length > 0 && next < tail.length && isToolMedia(tail[next]!)) {
      const last = results[results.length - 1]!;
      results[results.length - 1] = {
        toolCallId: last.toolCallId,
        outcome: foldToolMedia(last.outcome, tail[next]!),
      };
      next++;
    }
    const rest = tail.slice(next);
    if (rest.every((m) => m.role === "user")) {
      return {
        kind: "continue",
        blocks: rest.flatMap(userBlocks),
        toolResults: results,
        ...(aborted && { abortedBlocks: historyBlocks(tail, maxBytes) }),
      };
    }
  }
  return { kind: "catch-up", blocks: historyBlocks(tail, maxBytes) };
}

function hasNonEmptyBlock(blocks: AcpContentBlock[]): boolean {
  return blocks.some((b) => b.type !== "text" || b.text.trim() !== "");
}

export function decideForkDelta(
  record: SessionRecord | undefined,
  prompt: LanguageModelV3Prompt,
  maxBytes: number = MAX_PROMPT_BYTES,
): AcpContentBlock[] | undefined {
  if (!record || record.interrupted || record.pendingTurn || record.messageHashes.length === 0) return undefined;
  const msgs = prompt.filter((m) => m.role !== "system");
  const hashes = record.messageHashes;
  if (!matchesPrefix(hashes, msgs)) return undefined;
  const tail = skipAssistantReplies(msgs.slice(hashes.length));
  if (tail.length === 0) return undefined;
  const blocks = tail.every((m) => m.role === "user") ? tail.flatMap(userBlocks) : historyBlocks(tail, maxBytes);
  return hasNonEmptyBlock(blocks) ? blocks : undefined;
}
