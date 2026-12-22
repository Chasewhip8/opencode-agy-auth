import { AGY_TOOL_TIMEOUT_ENV, MCP_SOFT_TIMEOUT_MS, MIN_TOOL_TIMEOUT_MS } from "./constants";

function validMs(value: unknown): number | undefined {
  return typeof value === "number" && Number.isSafeInteger(value) && value > 0 ? value : undefined;
}

export function resolveSoftTimeoutMs(
  options: Record<string, unknown> | undefined,
  env: NodeJS.ProcessEnv,
): number {
  const ms = validMs(options?.toolTimeout) ?? validMs(Number(env[AGY_TOOL_TIMEOUT_ENV])) ?? MCP_SOFT_TIMEOUT_MS;
  return Math.min(MCP_SOFT_TIMEOUT_MS, Math.max(MIN_TOOL_TIMEOUT_MS, ms));
}
