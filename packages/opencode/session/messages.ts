import type {
  LanguageModelV3FilePart,
  LanguageModelV3Message,
  LanguageModelV3ToolResultOutput,
} from "@ai-sdk/provider";
import type { AcpContentBlock } from "../acp/wire";
import type { ToolImage, ToolOutcome, ToolResult } from "../bridge/pending";
import { AGY_ACP_PROVIDER_ID } from "../constants";

type UserMessage = Extract<LanguageModelV3Message, { role: "user" }>;

export function fileNote(file: { filename?: string; mediaType: string }): string {
  return `[file omitted: ${file.filename ?? file.mediaType ?? "attachment"}]`;
}

function base64Of(data: LanguageModelV3FilePart["data"]): string {
  return data instanceof Uint8Array ? Buffer.from(data).toString("base64") : String(data);
}

function fileKind(mediaType: string) {
  // Saved attachments can lack a media type.
  if (typeof mediaType !== "string") return undefined;
  if (mediaType.startsWith("image/")) return "image";
  if (mediaType.startsWith("audio/")) return "audio";
  if (mediaType.startsWith("video/") || mediaType === "application/pdf") return "file";
  return undefined;
}

export function userBlocks(message: UserMessage): AcpContentBlock[] {
  const blocks: AcpContentBlock[] = [];
  for (const part of message.content) {
    if (part.type === "text") {
      blocks.push({ type: "text", text: part.text });
      continue;
    }
    if (part.type !== "file") continue;
    const kind = fileKind(part.mediaType);
    if (!kind) {
      blocks.push({ type: "text", text: fileNote(part) });
      continue;
    }
    if (part.data instanceof URL) {
      blocks.push({ type: "text", text: `[${kind} url: ${part.data}]` });
      continue;
    }
    const name = typeof part.filename === "string" ? part.filename.trim() : "";
    const data = base64Of(part.data);
    if (kind === "file") {
      // agy requires a URI even for inline blobs.
      const uri = `file:///attachments/${encodeURIComponent(name || "attachment")}`;
      blocks.push({ type: "resource", resource: { uri, mimeType: part.mediaType, blob: data } });
    } else {
      if (name) blocks.push({ type: "text", text: `Attached ${kind}: ${name}` });
      blocks.push({ type: kind, data, mimeType: part.mediaType });
    }
  }
  return blocks;
}

type ToolContentPart = Extract<LanguageModelV3ToolResultOutput, { type: "content" }>["value"][number];
// Older tool results can retain the AI SDK's pre-v3 "media" tag in history.
type LegacyMedia = { type: "media"; mediaType: string; data: string; filename?: string };

function contentOutcome(parts: (ToolContentPart | LegacyMedia)[], failed: boolean): ToolOutcome {
  const lines: string[] = [];
  const images: ToolImage[] = [];
  for (const part of parts) {
    if (part.type === "text") lines.push(part.text);
    else if (part.type === "image-url") lines.push(`[image url: ${part.url}]`);
    else if (part.type === "image-data" || part.type === "media" || part.type === "file-data") {
      if (fileKind(part.mediaType) === "image") images.push({ data: String(part.data), mimeType: part.mediaType });
      else lines.push(fileNote(part));
    } else lines.push(`[${part.type}]`);
  }
  return { text: lines.join("\n"), isError: failed, ...(images.length ? { images } : {}) };
}

export function toOutcome(output: LanguageModelV3ToolResultOutput, failed = false): ToolOutcome {
  switch (output.type) {
    case "text":
    case "error-text":
      return { text: output.value, isError: failed || output.type === "error-text" };
    case "json":
    case "error-json":
      return { text: JSON.stringify(output.value), isError: failed || output.type === "error-json" };
    case "execution-denied":
      return { text: output.reason ?? "Execution denied", isError: true };
    case "content":
      return contentOutcome(output.value, failed);
  }
}

// OpenCode can lower a tool's attachments into a synthetic user message.
export function isToolMedia(message: LanguageModelV3Message): boolean {
  if (message.role !== "user" || message.content.length < 2) return false;
  const first = message.content[0];
  if (first?.type !== "text" || first.text !== "Attached media from tool result:") return false;
  return message.content.slice(1).every((part) => part.type === "file");
}

function appendToolMedia(outcome: ToolOutcome, media: UserMessage): void {
  const lines = outcome.text ? [outcome.text] : [];
  for (const part of media.content) {
    if (part.type !== "file") continue;
    const kind = fileKind(part.mediaType);
    if (part.data instanceof URL) lines.push(`[${kind ?? "file"} url: ${part.data}]`);
    else if (kind === "image") (outcome.images ??= []).push({ data: base64Of(part.data), mimeType: part.mediaType });
    else lines.push(fileNote(part));
  }
  outcome.text = lines.join("\n");
}

// A live tool step can be followed by media and user steering, but not another turn.
export function toolStep(tail: LanguageModelV3Message[]) {
  const toolResults: ToolResult[] = [];
  let aborted = false;
  let next = 0;
  for (const message of tail) {
    if (message.role !== "tool") break;
    next++;
    for (const part of message.content) {
      if (part.type !== "tool-result") continue;
      const flags = part.providerOptions?.[AGY_ACP_PROVIDER_ID];
      if (flags?.toolAborted === true) aborted = true;
      toolResults.push({ toolCallId: part.toolCallId, outcome: toOutcome(part.output, flags?.toolError === true) });
    }
  }
  const last = toolResults.at(-1);
  const media = tail[next];
  if (last && media?.role === "user" && isToolMedia(media)) {
    appendToolMedia(last.outcome, media);
    next++;
  }
  const steering = tail.slice(next);
  if (!steering.every((message) => message.role === "user")) return undefined;
  return { toolResults, blocks: steering.flatMap(userBlocks), aborted };
}
