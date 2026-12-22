import type { BridgeToolDef } from "./mcp-bridge";

export const SIGNATURE_MAX_CHARS = 300;
const MAX_DEPTH = 3;

const VALID_SCHEMA_TYPES = new Set(["string", "number", "integer", "boolean", "null", "array", "object"]);

type Schema = Record<string, unknown>;

function isSchema(v: unknown): v is Schema {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function properties(s: Schema): Schema | undefined {
  return isSchema(s.properties) ? s.properties : undefined;
}

function fields(s: Schema, depthLeft: number): string {
  const required = new Set(Array.isArray(s.required) ? s.required : []);
  return Object.entries(properties(s) ?? {})
    .map(([key, value]) => `${key}${required.has(key) ? "" : "?"}: ${render(value, depthLeft)}`)
    .join(", ");
}

function render(s: unknown, depthLeft: number): string {
  if (!isSchema(s)) return "any";
  if (Array.isArray(s.enum) && s.enum.length > 0) return s.enum.map((v) => JSON.stringify(v)).join("|");
  if ("const" in s) return JSON.stringify(s.const);
  const union =
    Array.isArray(s.anyOf) && s.anyOf.length > 0
      ? s.anyOf
      : Array.isArray(s.oneOf) && s.oneOf.length > 0
        ? s.oneOf
        : undefined;
  if (union) {
    if (depthLeft === 0) return "any";
    return union.map((u) => render(u, depthLeft - 1)).join("|");
  }
  if (Array.isArray(s.type)) {
    const types = s.type.filter((t): t is string => typeof t === "string" && VALID_SCHEMA_TYPES.has(t));
    return types.length > 0 ? types.join("|") : "any";
  }
  if (s.type === "array") {
    if (depthLeft === 0) return "[any]";
    return `[${render(s.items, depthLeft - 1)}]`;
  }
  if (s.type === "object" || properties(s)) {
    if (!properties(s) || depthLeft === 0) return "object";
    return `{${fields(s, depthLeft - 1)}}`;
  }
  return typeof s.type === "string" ? s.type : "any";
}

// agy exposes call_mcp_tool to the model without individual tool schemas.
export function toolSignature(tool: BridgeToolDef): string {
  const schema = tool.inputSchema;
  if (!properties(schema)) return tool.name;
  let sig = "";
  for (let depth = MAX_DEPTH; depth >= 0; depth--) {
    sig = `${tool.name}(${fields(schema, depth)})`;
    if (sig.length <= SIGNATURE_MAX_CHARS) return sig;
  }
  const suffix = "...)";
  return sig.slice(0, SIGNATURE_MAX_CHARS - suffix.length) + suffix;
}
