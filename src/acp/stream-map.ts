import type {
  LanguageModelV3FinishReason,
  LanguageModelV3StreamPart,
  LanguageModelV3Usage,
} from "@ai-sdk/provider";
import { ALLOWED_BUILTINS, BRIDGE_SERVER_NAME, BRIDGE_TOOL_NAME } from "./constants";
import type { BridgeCall } from "./mcp-bridge";
import type { AcpSessionUpdate, AcpToolCall, AcpUsage, PromptResult } from "./process";

export type ToolCallClass =
  | { kind: "bridge"; call: BridgeCall }
  | { kind: "builtin"; toolName: string }
  | { kind: "foreign-mcp"; serverName: string; toolName: string }
  | { kind: "violation"; toolName: string };

export type MappedEvent = { parts: LanguageModelV3StreamPart[] } & (
  | { bridgeCall?: BridgeCall; violation?: never }
  | { bridgeCall?: never; violation: { toolName: string } }
);

const TOOL_SUMMARY_KEY = "toolSummary";

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

export function stripToolSummary(input: unknown): unknown {
  if (isRecord(input) && TOOL_SUMMARY_KEY in input) {
    const { [TOOL_SUMMARY_KEY]: _omit, ...rest } = input;
    return rest;
  }
  return input;
}

export function classifyToolCall(tc: AcpToolCall): ToolCallClass {
  const name = tc.name;
  if (name === BRIDGE_TOOL_NAME) {
    const raw = isRecord(tc.rawInput) ? tc.rawInput : {};
    const serverName = raw.ServerName;
    const toolName = raw.ToolName;
    if (typeof serverName !== "string" || typeof toolName !== "string") {
      return { kind: "violation", toolName: name };
    }
    if (serverName === BRIDGE_SERVER_NAME) {
      const args = raw.Arguments === undefined ? {} : stripToolSummary(raw.Arguments);
      return { kind: "bridge", call: { callId: tc.toolCallId, toolName, input: args } };
    }
    return { kind: "foreign-mcp", serverName, toolName };
  }
  if (name !== undefined && ALLOWED_BUILTINS.has(name)) return { kind: "builtin", toolName: name };
  return { kind: "violation", toolName: name ?? "" };
}

function inputJson(tc: AcpToolCall, cls: Extract<ToolCallClass, { kind: "builtin" | "foreign-mcp" }>): string {
  if (cls.kind === "foreign-mcp" && isRecord(tc.rawInput) && tc.rawInput.Arguments !== undefined) {
    return JSON.stringify(tc.rawInput.Arguments);
  }
  return JSON.stringify(tc.rawInput ?? {});
}

function resultText(tc: AcpToolCall): string {
  const text = tc.content?.[0]?.content?.text;
  if (typeof text === "string") return text;
  if (typeof tc.rawOutput === "string") return tc.rawOutput;
  if (tc.rawOutput !== undefined && tc.rawOutput !== null) return JSON.stringify(tc.rawOutput);
  return "";
}

export function cancelledCallText(toolName: string): string {
  return (
    `agy cancelled ${toolName} because another call in the same step was denied or failed. ` +
    "Retry it; to read a file, use the OpenCode read tool."
  );
}

const AGY_RETRY_LINE =
  /^\s*⚠ API error \(attempt \d+\): (?:RESOURCE_EXHAUSTED|UNAVAILABLE|INTERNAL|DEADLINE_EXCEEDED|OVERLOADED|[^\n]*\bcode (?:429|500|502|503|504)\b)[^\n]*\s*$/;
const AGY_RATE_LIMIT_LINE =
  /^\s*⚠ ((?:RESOURCE_EXHAUSTED \(code 429\)|NON_RETRYABLE_QUOTA_EXCEEDED|(?:5-hour (?:third-party )?)?[Uu]sage limit reached|(?:(?:[Tt]hird-party|[Ii]ndividual) )?[Qq]uota reached)[^\n]*?)\s*$/;

export class StreamMapper {
  private open: { kind: "text" | "reasoning"; id: string } | undefined;
  private counter = 0;
  private readonly seen = new Set<string>();
  private readonly providerCalls = new Map<string, string>();
  rateLimit?: string;
  failedCalls: string[] = [];

  constructor(private readonly idPrefix = "") {}

  map(update: AcpSessionUpdate): MappedEvent {
    switch (update.sessionUpdate) {
      case "agent_message_chunk": {
        // agy sends retry notices and quota errors as chat text.
        const text = update.content?.type === "text" ? update.content.text : undefined;
        if (text !== undefined && AGY_RETRY_LINE.test(text)) return { parts: [] };
        const final = text === undefined ? null : AGY_RATE_LIMIT_LINE.exec(text);
        if (final?.[1]) {
          this.rateLimit = final[1];
          return { parts: [] };
        }
        return { parts: this.chunk("text", update.content) };
      }
      case "agent_thought_chunk":
        return { parts: this.chunk("reasoning", update.content) };
      case "tool_call":
        return this.toolCall(update);
      case "tool_call_update":
        return { parts: this.toolUpdate(update) };
      default:
        return { parts: [] };
    }
  }

  flush(): LanguageModelV3StreamPart[] {
    const open = this.open;
    if (!open) return [];
    this.open = undefined;
    return [{ type: `${open.kind}-end`, id: open.id }];
  }

  finish(): LanguageModelV3StreamPart[] {
    const parts = this.flush();
    // agy can omit a terminal update after denial or abort; OpenCode requires a result.
    for (const [toolCallId, toolName] of this.providerCalls) {
      this.failedCalls.push(toolName);
      parts.push({
        type: "tool-result",
        toolCallId,
        toolName,
        result: `agy did not report a result for ${toolName}`,
        isError: true,
      });
    }
    this.providerCalls.clear();
    return parts;
  }

  private chunk(kind: "text" | "reasoning", content: { type: string; text?: string }): LanguageModelV3StreamPart[] {
    if (content?.type !== "text" || !content.text) return [];
    if (kind === "text") this.failedCalls = [];
    const parts: LanguageModelV3StreamPart[] = [];
    if (this.open?.kind !== kind) {
      parts.push(...this.flush());
      const id = `${this.idPrefix}${kind}-${this.counter++}`;
      this.open = { kind, id };
      parts.push({ type: `${kind}-start`, id });
    }
    parts.push({ type: `${kind}-delta`, id: this.open.id, delta: content.text });
    return parts;
  }

  private toolCall(tc: AcpToolCall): MappedEvent {
    if (this.seen.has(tc.toolCallId)) return { parts: [] };
    this.seen.add(tc.toolCallId);
    const cls = classifyToolCall(tc);
    const parts = this.flush();
    switch (cls.kind) {
      case "violation":
        return { parts, violation: { toolName: cls.toolName } };
      case "bridge":
        parts.push({
          type: "tool-call",
          toolCallId: tc.toolCallId,
          toolName: cls.call.toolName,
          input: JSON.stringify(cls.call.input),
        });
        return { parts, bridgeCall: cls.call };
      default: {
        const toolName = cls.kind === "builtin" ? cls.toolName : `${cls.serverName}/${cls.toolName}`;
        this.providerCalls.set(tc.toolCallId, toolName);
        parts.push({
          type: "tool-call",
          toolCallId: tc.toolCallId,
          toolName,
          input: inputJson(tc, cls),
          providerExecuted: true,
        });
        // agy reports the siblings of a denied call as new calls that are already failed.
        parts.push(...this.toolUpdate(tc));
        return { parts };
      }
    }
  }

  private toolUpdate(tc: AcpToolCall): LanguageModelV3StreamPart[] {
    const toolName = this.providerCalls.get(tc.toolCallId);
    if (toolName === undefined) return [];
    if (tc.status !== "completed" && tc.status !== "failed") return [];
    this.providerCalls.delete(tc.toolCallId);
    const parts = this.flush();
    const failed = tc.status === "failed";
    if (failed) this.failedCalls.push(toolName);
    const text = resultText(tc);
    parts.push({
      type: "tool-result",
      toolCallId: tc.toolCallId,
      toolName,
      result: failed && text === "" ? cancelledCallText(toolName) : text,
      ...(failed ? { isError: true } : {}),
    });
    return parts;
  }
}

export function mapStopReason(r: PromptResult["stopReason"]): LanguageModelV3FinishReason {
  switch (r) {
    case "end_turn":
      return { unified: "stop", raw: r };
    case "max_tokens":
    case "max_turn_requests":
      return { unified: "length", raw: r };
    case "refusal":
      return { unified: "content-filter", raw: r };
    default:
      return { unified: "other", raw: r };
  }
}

export function mapUsage(u?: AcpUsage): LanguageModelV3Usage {
  const noCache = u?.inputTokens;
  const cacheRead = u?.cachedReadTokens;
  const cacheWrite = u?.cachedWriteTokens;
  const output = u?.outputTokens;
  const reasoning = u?.thoughtTokens;
  const hasInput = noCache !== undefined || cacheRead !== undefined || cacheWrite !== undefined;
  return {
    inputTokens: {
      total: hasInput ? (noCache ?? 0) + (cacheRead ?? 0) + (cacheWrite ?? 0) : undefined,
      noCache,
      cacheRead,
      cacheWrite,
    },
    outputTokens: {
      total: output,
      text: output !== undefined && reasoning !== undefined ? Math.max(0, output - reasoning) : undefined,
      reasoning,
    },
  };
}
