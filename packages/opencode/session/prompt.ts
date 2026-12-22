import { createHash } from "node:crypto";
import type { LanguageModelV3Message } from "@ai-sdk/provider";
import { Predicate } from "effect";
import type { BridgeToolDef } from "../bridge/server";
import { toolSignature } from "../bridge/signature";
import { BRIDGE_SERVER_NAME, BRIDGE_TOOL_NAME } from "../constants";

function canonical(value: unknown): unknown {
  if (value instanceof Uint8Array) return Buffer.from(value).toString("base64");
  if (value instanceof URL) return value.toString();
  if (Array.isArray(value)) return value.map(canonical);
  if (!Predicate.isObject(value)) return value;
  const sorted: Record<string, unknown> = {};
  for (const key of Object.keys(value).sort()) {
    if (key === "providerOptions") continue;
    const field = value[key];
    if (field !== undefined) sorted[key] = canonical(field);
  }
  return sorted;
}

// Persisted hashes and checkpoint tool inputs share the same JSON representation.
export function canonicalJson(value: unknown): string {
  return JSON.stringify(canonical(value));
}

function digest(value: unknown): string {
  return createHash("sha256").update(canonicalJson(value)).digest("hex");
}

// Model switches can strip reasoning and merge text parts without editing history.
export function hashMessage({ role, content }: LanguageModelV3Message): string {
  if (!Array.isArray(content)) return digest({ role, content });
  const visible: unknown[] = [];
  let text = "";
  for (const part of content) {
    if (part.type === "reasoning") continue;
    if (part.type === "text") {
      text += part.text;
      continue;
    }
    if (text) visible.push({ type: "text", text });
    text = "";
    visible.push(part);
  }
  if (text) visible.push({ type: "text", text });
  return digest({ role, content: visible });
}

export function matchesPrefix(hashes: string[], messages: LanguageModelV3Message[]): boolean {
  if (hashes.length > messages.length) return false;
  return hashes.every((hash, i) => {
    const message = messages[i]!;
    if (hashMessage(message) === hash) return true;
    // 1.6.1 included reasoning and text boundaries.
    return digest({ role: message.role, content: message.content }) === hash;
  });
}

// Keep the tool index and the session fingerprint independent of registration order.
function sortTools(tools: BridgeToolDef[]): BridgeToolDef[] {
  return [...tools].sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
}

export function fingerprintOf(
  system: string,
  tools: BridgeToolDef[],
  auth: { method: string; identity: string },
  cwd?: string,
): string {
  return digest({ system, tools: sortTools(tools), authMethod: auth.method, authIdentity: auth.identity, cwd });
}

export function renderToolIndex(tools: BridgeToolDef[]): string {
  if (tools.length === 0) return "";
  const lines = sortTools(tools).map((tool) => {
    const first = tool.description?.split("\n")[0]?.trim();
    const sig = toolSignature(tool);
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
