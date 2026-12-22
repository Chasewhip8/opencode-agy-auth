import { appendFileSync, mkdirSync } from "node:fs";
import path from "node:path";
import { agyAcpDataDir } from "../constants";

export type AgyDebugLog = (event: string, detail?: string) => void;

export const AGY_ACP_DEBUG_ENV = "AGY_ACP_DEBUG";
export const AGY_ACP_DEBUG_FILE_ENV = "AGY_ACP_DEBUG_FILE";

export function createAgyDebugLog(
  env: NodeJS.ProcessEnv = process.env,
  secrets: (string | undefined)[] = [],
): AgyDebugLog | undefined {
  if (env[AGY_ACP_DEBUG_ENV] !== "1") return undefined;
  const file = env[AGY_ACP_DEBUG_FILE_ENV] || path.join(agyAcpDataDir(env), "debug.log");
  // RPC traces escape secrets as JSON. Redacting shorter prefixes first would expose suffixes.
  const values = secrets.flatMap((s) => (s ? [s, JSON.stringify(s).slice(1, -1)] : []));
  const hidden = [...new Set(values)].sort((a, b) => b.length - a.length);
  return (event, detail) => {
    try {
      let line = detail === undefined ? event : `${event} ${detail}`;
      for (const secret of hidden) line = line.split(secret).join("[redacted]");
      mkdirSync(path.dirname(file), { recursive: true, mode: 0o700 });
      appendFileSync(file, `${new Date().toISOString()} ${line}\n`, { mode: 0o600 });
    } catch {}
  };
}
