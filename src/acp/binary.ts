import { execFile } from "node:child_process";
import { access, constants as fsConstants, stat } from "node:fs/promises";
import path from "node:path";
import { promisify } from "node:util";
import { Effect, Option, Predicate, Schema } from "effect";
import { MIN_AGY_VERSION, MODELS_EXEC_TIMEOUT_MS } from "./constants";
import type { AcpModelInfo } from "./process";

export type ExecFn = (
  file: string,
  args: string[],
  opts?: { env?: NodeJS.ProcessEnv; timeoutMs?: number; signal?: AbortSignal },
) => Promise<{ stdout: string; stderr: string }>;

export type AgyProbe =
  | { status: "missing" }
  | { status: "too_old"; path: string; version: string }
  | { status: "ready"; path: string; version: string }
  | { status: "failed"; path: string; error: string };

export function compareVersions(a: string, b: string): number {
  const pa = a.split(".").map((n) => Number.parseInt(n, 10) || 0);
  const pb = b.split(".").map((n) => Number.parseInt(n, 10) || 0);
  const len = Math.max(pa.length, pb.length);
  for (let i = 0; i < len; i++) {
    const diff = (pa[i] ?? 0) - (pb[i] ?? 0);
    if (diff !== 0) return diff < 0 ? -1 : 1;
  }
  return 0;
}

const isExecutable = Effect.fnUntraced(function* (file: string, platform: NodeJS.Platform) {
  const info = yield* Effect.tryPromise(() => stat(file));
  if (!info.isFile()) return false;
  yield* Effect.tryPromise(() => access(file, platform === "win32" ? fsConstants.F_OK : fsConstants.X_OK));
  return true;
}, Effect.orElseSucceed(() => false));

/**
 * Only directly spawnable Windows executable extensions. Node >= 18.20.2 / 20.12.2 / 22+
 * rejects `.cmd`/`.bat` (and other shell scripts) with EINVAL when `shell: true` is disabled.
 */
const DIRECT_WIN_EXTS = new Set([".exe", ".com"]);

function windowsExtensions(env: NodeJS.ProcessEnv): string[] {
  const raw = env.PATHEXT ?? env.Pathext ?? "";
  const seen = new Set<string>();
  const out: string[] = [];
  for (const part of raw.split(";")) {
    const trimmed = part.trim();
    if (!trimmed) continue;
    const ext = trimmed.startsWith(".") ? trimmed : `.${trimmed}`;
    const lower = ext.toLowerCase();
    if (!DIRECT_WIN_EXTS.has(lower) || seen.has(lower)) continue;
    seen.add(lower);
    out.push(lower);
    if (ext !== lower) out.push(ext);
  }
  return out.length > 0 ? out : [".exe", ".com"];
}

/**
 * OPENCODE_AGY_PATH wins when set and executable; otherwise `agy` is looked up
 * on PATH (with directly spawnable PATHEXT binaries and standard install
 * fallbacks on Windows). A non-executable override falls back to the PATH lookup.
 */
export const resolveAgyPathEffect = Effect.fnUntraced(function* (
  env: NodeJS.ProcessEnv = process.env,
  platform: NodeJS.Platform = process.platform,
): Effect.fn.Return<string | null> {
  const isWin = platform === "win32";
  const exts = isWin ? windowsExtensions(env) : [];

  const override = env.OPENCODE_AGY_PATH;
  if (override) {
    if (yield* isExecutable(override, platform)) return override;
    if (isWin) {
      const lowerOverride = override.toLowerCase();
      if (!exts.some((ext) => lowerOverride.endsWith(ext.toLowerCase()))) {
        for (const ext of exts) {
          const candidate = `${override}${ext}`;
          if (yield* isExecutable(candidate, platform)) return candidate;
        }
      }
    }
  }

  const rawPath = isWin ? (env.PATH ?? env.Path ?? "") : (env.PATH ?? "");
  const delimiter = isWin ? ";" : path.delimiter;
  for (const rawEntry of rawPath.split(delimiter)) {
    const entry = isWin ? rawEntry.replace(/^"|"$/g, "") : rawEntry;
    if (!entry) continue;
    if (isWin) {
      for (const ext of exts) {
        const candidate = path.join(entry, `agy${ext}`);
        if (yield* isExecutable(candidate, platform)) return candidate;
      }
    } else {
      const candidate = path.join(entry, "agy");
      if (yield* isExecutable(candidate, platform)) return candidate;
    }
  }

  if (isWin) {
    const fallbacks: string[] = [];
    if (env.LOCALAPPDATA) fallbacks.push(path.join(env.LOCALAPPDATA, "agy", "bin", "agy.exe"));
    if (env.USERPROFILE) fallbacks.push(path.join(env.USERPROFILE, ".local", "bin", "agy.exe"));
    for (const candidate of fallbacks) {
      if (yield* isExecutable(candidate, platform)) return candidate;
    }
  }

  return null;
});

const runFile = promisify(execFile);
export const defaultExec: ExecFn = (file, args, opts) =>
  runFile(file, args, {
    env: opts?.env,
    timeout: opts?.timeoutMs ?? 10_000,
    windowsHide: true,
    signal: opts?.signal,
  });

export function execAgy(
  exec: ExecFn,
  file: string,
  args: string[],
  opts?: Parameters<ExecFn>[2],
) {
  return Effect.tryPromise({
    try: (signal) => exec(file, args, { ...opts, signal }),
    catch: (error) => error instanceof Error ? error : new Error(String(error)),
  });
}

export const probeAgyEffect = Effect.fn("probeAgy")(function* (
  env: NodeJS.ProcessEnv = process.env,
  exec: ExecFn = defaultExec,
): Effect.fn.Return<AgyProbe> {
  const agyPath = yield* resolveAgyPathEffect(env);
  if (!agyPath) return { status: "missing" };
  const result = yield* Effect.result(execAgy(exec, agyPath, ["--version"], { env }));
  if (result._tag === "Failure") return { status: "failed", path: agyPath, error: result.failure.message };
  const { stdout } = result.success;
  const version = /(\d+\.\d+\.\d+)/.exec(stdout)?.[1];
  if (!version) {
    return {
      status: "failed",
      path: agyPath,
      error: `Could not parse agy version from output: ${stdout.trim()}`,
    };
  }
  return compareVersions(version, MIN_AGY_VERSION) < 0
    ? { status: "too_old", path: agyPath, version }
    : { status: "ready", path: agyPath, version };
});

const decodeModels = Schema.decodeOption(Schema.fromJsonString(Schema.Struct({
  event: Schema.Literal("command_result"),
  command: Schema.Struct({ data: Schema.Struct({ models: Schema.Array(Schema.Unknown) }) }),
})));

function toModelInfo(raw: unknown): AcpModelInfo | undefined {
  if (!Predicate.isObject(raw)) return undefined;
  const { id, label } = raw;
  if (typeof id !== "string" || !id) return undefined;
  return typeof label === "string" ? { modelId: id, name: label } : { modelId: id };
}

/**
 * Parses `agy --output-format stream-json models` NDJSON output. Returns the
 * models from the first `command_result` line, or undefined when no such
 * line exists (unrecognized output).
 */
export function parseAgyModelsOutput(stdout: string): AcpModelInfo[] | undefined {
  for (const line of stdout.split("\n")) {
    const event = decodeModels(line);
    if (Option.isNone(event)) continue;
    const seen = new Set<string>();
    const models: AcpModelInfo[] = [];
    for (const entry of event.value.command.data.models) {
      const info = toModelInfo(entry);
      if (!info || seen.has(info.modelId)) continue;
      seen.add(info.modelId);
      models.push(info);
    }
    return models;
  }
  return undefined;
}

export const listAgyModelsEffect = Effect.fn("listAgyModels")(function* (
  agyPath: string,
  env: NodeJS.ProcessEnv,
  exec: ExecFn = defaultExec,
): Effect.fn.Return<{ models: AcpModelInfo[]; recognized: boolean }, Error> {
  const { stdout } = yield* execAgy(exec, agyPath, ["--output-format", "stream-json", "models"], {
    env,
    timeoutMs: MODELS_EXEC_TIMEOUT_MS,
  });
  const models = parseAgyModelsOutput(stdout);
  return models ? { models, recognized: true } : { models: [], recognized: false };
});
