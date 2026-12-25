import { isDeepStrictEqual } from "node:util";
import type { AcpPermissionRequest, AcpPermissionResponse, AcpToolCall } from "../acp/wire";
import { ALLOWED_BUILTINS, BRIDGE_SERVER_NAME, BRIDGE_TOOL_NAME } from "../constants";

export interface BridgeCall {
  callId: string;
  toolName: string;
  input: unknown;
}

export type ToolCallClass =
  | { kind: "bridge"; call: BridgeCall }
  | { kind: "incomplete-mcp" }
  | { kind: "builtin"; toolName: string }
  | { kind: "foreign-mcp"; serverName: string; toolName: string }
  | { kind: "violation"; toolName: string };

const TOOL_SUMMARY_KEY = "toolSummary";

export function isRecord(v: unknown): v is Record<string, unknown> {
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
    if (typeof serverName !== "string" || !serverName || typeof toolName !== "string" || !toolName.trim()) {
      return { kind: "incomplete-mcp" };
    }
    if (serverName === BRIDGE_SERVER_NAME) {
      if (raw.Arguments !== undefined && !isRecord(raw.Arguments)) return { kind: "incomplete-mcp" };
      const args = raw.Arguments === undefined ? {} : stripToolSummary(raw.Arguments);
      return { kind: "bridge", call: { callId: tc.toolCallId, toolName, input: args } };
    }
    return { kind: "foreign-mcp", serverName, toolName };
  }
  if (name !== undefined && ALLOWED_BUILTINS.has(name)) return { kind: "builtin", toolName: name };
  return { kind: "violation", toolName: name ?? "" };
}

// ACP treats null like omission on updates, including permission requests.
// A new rawInput must stand on its own: never splice a server, tool or
// arguments from two different snapshots together.
export function refineMcpCall(previous: AcpToolCall, update: AcpToolCall): AcpToolCall | undefined {
  if (previous.name !== BRIDGE_TOOL_NAME || (update.name !== undefined && update.name !== previous.name)) return;
  if (update.rawInput == null) return previous;
  const before = previous.rawInput;
  const next = update.rawInput;
  if (!isRecord(next)) return;
  if (before != null) {
    if (!isRecord(before)) return;
    if (before.ServerName !== undefined && before.ServerName !== next.ServerName) return;
    if (before.ToolName !== undefined && before.ToolName !== next.ToolName) return;
    // Once a target has been advertised, omitted Arguments already means {}.
    if (before.Arguments !== undefined || classifyToolCall(previous).kind === "bridge") {
      const oldInput = before.Arguments === undefined ? {} : stripToolSummary(before.Arguments);
      const newInput = next.Arguments === undefined ? {} : stripToolSummary(next.Arguments);
      if (!isDeepStrictEqual(oldInput, newInput)) return;
    }
  }
  return { ...previous, rawInput: next };
}

export function decidePermission(
  req: AcpPermissionRequest,
  accepts?: (call: BridgeCall) => boolean,
): {
  response: AcpPermissionResponse;
  allowed: boolean;
} {
  // Only bridge calls pass through OpenCode's execution permissions.
  const tc = req.toolCall;
  const cls = tc && classifyToolCall(tc);
  const allowed =
    cls?.kind === "bridge" && tc.status !== "failed" && tc.status !== "completed" && (!accepts || accepts(cls.call));
  const action = allowed ? "allow" : "reject";
  const options = req.options ?? [];
  const option = options.find((o) => o.kind === `${action}_once`) ?? options.find((o) => o.kind === `${action}_always`);
  return {
    response: { outcome: option ? { outcome: "selected", optionId: option.optionId } : { outcome: "cancelled" } },
    allowed,
  };
}
