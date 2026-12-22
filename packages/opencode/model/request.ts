import type { LanguageModelV3CallOptions, SharedV3Warning } from "@ai-sdk/provider";
import type { BridgeToolDef } from "../bridge/server";
import { FORK_HEADER, KIND_HEADER, SESSION_HEADER } from "../constants";
import type { AgyAuth, ReportContextLimit, SessionDependencies } from "../session/live";
import type { Output } from "./output";

export interface ModelRequest {
  modelId: string;
  deps: SessionDependencies;
  prompt: LanguageModelV3CallOptions["prompt"];
  signal: AbortSignal | undefined;
  auth: AgyAuth;
  cwd: string;
  report: ReportContextLimit;
  output: Output;
}

const UNSUPPORTED_SETTINGS = [
  "maxOutputTokens",
  "temperature",
  "stopSequences",
  "topP",
  "topK",
  "presencePenalty",
  "frequencyPenalty",
  "seed",
] as const;

export interface PrimaryCall {
  role: "primary";
  key: string;
  forkSourceKey: string | undefined;
  system: string;
  tools: BridgeToolDef[];
}

export interface SideCall {
  role: "side";
  kind: string | undefined;
  sourceSessionId: string | undefined;
  system: string;
}

type CallContext = PrimaryCall | SideCall;

export function authKeyOf(auth: AgyAuth): string {
  return `${auth.method}:${auth.identity}`;
}

function headerValue(headers: Record<string, string | undefined> | undefined, name: string): string | undefined {
  for (const [k, v] of Object.entries(headers ?? {})) if (k.toLowerCase() === name && v) return v;
  return undefined;
}

export function prepareCall(o: LanguageModelV3CallOptions): { warnings: SharedV3Warning[]; ctx: CallContext } {
  const warnings: SharedV3Warning[] = [];
  for (const setting of UNSUPPORTED_SETTINGS) {
    if (o[setting] !== undefined) warnings.push({ type: "unsupported", feature: setting });
  }
  if (o.responseFormat?.type === "json") warnings.push({ type: "unsupported", feature: "responseFormat" });
  const tools: BridgeToolDef[] = [];
  if (o.toolChoice?.type !== "none") {
    for (const tool of o.tools ?? []) {
      if (tool.type === "function") {
        tools.push({
          name: tool.name,
          ...(tool.description !== undefined ? { description: tool.description } : {}),
          inputSchema: tool.inputSchema as BridgeToolDef["inputSchema"],
        });
      } else {
        warnings.push({ type: "unsupported", feature: `provider-defined tool ${tool.name}` });
      }
    }
  }
  const system = o.prompt
    .filter((m) => m.role === "system")
    .map((m) => m.content)
    .join("\n\n");
  const kind = headerValue(o.headers, KIND_HEADER);
  const sessionId = headerValue(o.headers, SESSION_HEADER);
  if (!sessionId || (kind && kind !== "primary")) {
    return { warnings, ctx: { role: "side", kind, sourceSessionId: sessionId, system } };
  }
  const source = headerValue(o.headers, FORK_HEADER);
  const forkSourceKey = source === sessionId ? undefined : source;
  return { warnings, ctx: { role: "primary", key: sessionId, forkSourceKey, system, tools } };
}
