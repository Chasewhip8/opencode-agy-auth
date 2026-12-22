import type { AcpPermissionRequest, AcpPermissionResponse, AcpToolCall } from "../acp/wire";
import { ALLOWED_BUILTINS, BRIDGE_SERVER_NAME, BRIDGE_TOOL_NAME } from "../constants";

export interface BridgeCall {
  callId: string;
  toolName: string;
  input: unknown;
}

export type ToolCallClass =
  | { kind: "bridge"; call: BridgeCall }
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

export function decidePermission(req: AcpPermissionRequest): {
  response: AcpPermissionResponse;
  allowed: boolean;
} {
  // Only bridge calls pass through OpenCode's execution permissions.
  const allowed = req.toolCall != null && classifyToolCall(req.toolCall).kind === "bridge";
  const action = allowed ? "allow" : "reject";
  const options = req.options ?? [];
  const option = options.find((o) => o.kind === `${action}_once`) ?? options.find((o) => o.kind === `${action}_always`);
  return {
    response: { outcome: option ? { outcome: "selected", optionId: option.optionId } : { outcome: "cancelled" } },
    allowed,
  };
}
