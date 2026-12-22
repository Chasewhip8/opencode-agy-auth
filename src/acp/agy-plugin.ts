import { randomUUID } from "node:crypto";
import { constants, existsSync } from "node:fs";
import { copyFile, lstat, mkdir, mkdtemp, readFile, rename, rm, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { Clock, Duration, Effect, Exit, Predicate, Schema, Semaphore } from "effect";
import { defaultExec, execAgy, type ExecFn } from "./binary";
import { AGY_PLUGIN_NAME, agyAcpDataDir } from "./constants";

/** Bump whenever any file under agy-plugin/ changes (must equal plugin.json version). */
export const AGY_PLUGIN_VERSION = "1.2.1";

export const AGY_PLUGIN_NOTICE =
  'google-agy-acp installed the agy plugin "opencode-bridge" into agy\'s global plugins (~/.gemini/config/plugins/) so agy can call OpenCode tools. Remove it with: agy plugin uninstall opencode-bridge';

const Stamp = Schema.Struct({
  version: Schema.String,
  nodePath: Schema.String,
  dir: Schema.String,
  installedAt: Schema.Number,
  launchEnv: Schema.optionalKey(Schema.Record(Schema.String, Schema.String)),
});
export type AgyPluginStamp = typeof Stamp.Type;
const decodeStamp = Schema.decodeEffect(Schema.fromJsonString(Stamp));

/**
 * Compiled OpenCode is a bun binary: running it with a script path starts
 * OpenCode itself unless BUN_BE_BUN=1 makes it behave as plain bun.
 */
export function bridgeLaunchEnv(
  versions: { node?: string; bun?: string } = process.versions,
): Record<string, string> | undefined {
  return versions.bun ? { BUN_BE_BUN: "1" } : undefined;
}

function sameEnv(a: Record<string, string> | undefined, b: Record<string, string> | undefined): boolean {
  return JSON.stringify(a ?? null) === JSON.stringify(b ?? null);
}

export type AgyPluginStatus = "installed" | "updated" | "current";

export function parsePluginListState(
  stdout: string,
  name: string = AGY_PLUGIN_NAME,
): "enabled" | "disabled" | "missing" {
  for (const rawLine of stdout.split(/\r?\n/)) {
    const line = rawLine.trim().replace(/^[-*]\s+/, "");
    if (!line.startsWith(name)) continue;
    const next = line[name.length];
    if (next !== undefined && !/[\s(]/.test(next)) continue;
    return /\bdisabled\b/i.test(line.slice(name.length)) ? "disabled" : "enabled";
  }
  return "missing";
}

export function agyPluginTemplateDir(): string {
  let dir = path.dirname(fileURLToPath(import.meta.url));
  for (let i = 0; i < 6; i++) {
    const candidate = path.join(dir, "agy-plugin");
    if (existsSync(path.join(candidate, "plugin.json"))) return candidate;
    const parent = path.dirname(dir);
    if (parent === dir) break;
    dir = parent;
  }
  throw new Error("agy-plugin template directory not found");
}

function fileIO<A>(run: () => Promise<A>) {
  return Effect.tryPromise({ try: run, catch: (error) => error instanceof Error ? error : new Error(String(error)) });
}

const bridgePath = Effect.fnUntraced(function* (file: string) {
  const info = yield* fileIO(() => lstat(file)).pipe(
    Effect.catchIf((error) => "code" in error && error.code === "ENOENT", () => Effect.succeed(undefined)),
  );
  if (info?.isSymbolicLink()) return yield* Effect.fail(new Error(`Refusing linked bridge path: ${file}`));
  return info;
});

const proxy = "bridge-proxy.mts";
const templateFiles = ["plugin.json", proxy, "agents/opencode.md", "agents/opencode-side.md"];
const privateFile = { mode: 0o600, flag: "wx" };

/** Publish a complete private copy. Never overwrite the template or repair an old copy in place. */
export const materializeAgyPluginEffect = Effect.fn("materializeAgyPlugin")(function* (o: {
  templateDir: string;
  dataDir: string;
  nodePath: string;
  version: string;
  launchEnv?: Record<string, string>;
}) {
  const root = path.resolve(o.dataDir, "agy-plugin");
  if (path.basename(o.version) !== o.version) return yield* Effect.fail(new Error("Invalid bridge version"));
  yield* bridgePath(root);
  yield* fileIO(() => mkdir(root, { recursive: true, mode: 0o700 }));
  const dir = path.join(root, `${o.version}-${randomUUID()}`);
  const staging = yield* Effect.acquireRelease(
    fileIO(() => mkdtemp(path.join(root, ".staging-"))),
    (owned, exit) => Exit.isFailure(exit)
      ? Effect.ignore(fileIO(() => rm(owned, { recursive: true, force: true })))
      : Effect.void,
  );
  yield* fileIO(() => mkdir(path.join(staging, "agents"), { mode: 0o700 }));
  // Copy only the shipped files. In particular, don't copy the read-only placeholder config.
  yield* bridgePath(path.join(o.templateDir, "agents"));
  for (const name of templateFiles) {
    const src = path.join(o.templateDir, name);
    yield* bridgePath(src);
    yield* fileIO(() => copyFile(src, path.join(staging, name), constants.COPYFILE_EXCL));
  }
  const config = {
    mcpServers: {
      bridge: {
        command: o.nodePath,
        args: [path.join(dir, proxy)],
        ...(o.launchEnv ? { env: o.launchEnv } : {}),
      },
    },
  };
  yield* fileIO(() => writeFile(path.join(staging, "mcp_config.json"), `${JSON.stringify(config, null, 2)}\n`, privateFile));
  yield* fileIO(() => rename(staging, dir));
  return dir;
}, Effect.scoped);

const isMaterialized = Effect.fnUntraced(function* (root: string, dir: string) {
  if (path.dirname(dir) !== root || !path.basename(dir).startsWith(`${AGY_PLUGIN_VERSION}-`)) return false;
  if (!(yield* bridgePath(dir))?.isDirectory()) return false;
  if (!(yield* bridgePath(path.join(dir, "agents")))?.isDirectory()) return false;
  for (const name of [...templateFiles, "mcp_config.json"]) {
    if (!(yield* bridgePath(path.join(dir, name)))?.isFile()) return false;
  }
  return true;
});

function errorText(error: unknown): string {
  const stderr = Predicate.hasProperty(error, "stderr") ? error.stderr : undefined;
  if (typeof stderr === "string" && stderr.trim()) return stderr.trim();
  return error instanceof Error ? error.message : String(error);
}

interface InstallerOptions {
  agyPath: string;
  templateDir?: string;
  dataDir?: string;
  nodePath?: string;
  launchEnv?: Record<string, string>;
  exec?: ExecFn;
}

// agy has one global plugin registry, even when OpenCode registers several projects.
const installs = Semaphore.makeUnsafe(1);

export const ensureAgyPluginEffect = Effect.fn("ensureAgyPlugin")(function* (
  o: InstallerOptions,
): Effect.fn.Return<{ status: AgyPluginStatus; dir: string; version: string }, Error> {
  const dataDir = o.dataDir ?? agyAcpDataDir();
  const nodePath = o.nodePath ?? process.execPath;
  const launchEnv = o.launchEnv ?? bridgeLaunchEnv();
  const plugin = (...args: string[]) => execAgy(o.exec ?? defaultExec, o.agyPath, ["plugin", ...args]);
  const version = AGY_PLUGIN_VERSION;
  const root = path.resolve(dataDir, "agy-plugin");
  const stampFile = path.join(root, "installed.json");
  yield* bridgePath(root);
  const stampInfo = yield* bridgePath(stampFile);
  const stamp = stampInfo?.isFile()
    ? yield* fileIO(() => readFile(stampFile, "utf8")).pipe(Effect.flatMap(decodeStamp), Effect.orElseSucceed(() => null))
    : null;
  const pluginState = yield* plugin("list").pipe(
    Effect.map(({ stdout }) => parsePluginListState(stdout)),
    Effect.orElseSucceed(() => "missing" as const),
  );
  const listed = pluginState !== "missing";
  const stale = stamp !== null && (stamp.version !== version || stamp.nodePath !== nodePath || !sameEnv(stamp.launchEnv, launchEnv));
  if (stamp && listed && !stale && (yield* isMaterialized(root, stamp.dir))) {
    if (pluginState === "enabled") return { status: "current", dir: stamp.dir, version };
    if (yield* Effect.isSuccess(plugin("enable", AGY_PLUGIN_NAME))) {
      return { status: "updated", dir: stamp.dir, version };
    }
  }

  const templateDir = o.templateDir ?? (yield* Effect.try({ try: agyPluginTemplateDir, catch: (e) => new Error(errorText(e)) }));
  const dir = yield* materializeAgyPluginEffect({
    templateDir,
    dataDir,
    nodePath,
    version,
    ...(launchEnv ? { launchEnv } : {}),
  });

  if (stamp || listed) yield* Effect.ignore(plugin("uninstall", AGY_PLUGIN_NAME));
  // Keep a complete copy on CLI failure so the manual recovery command works.
  yield* plugin("install", dir).pipe(
    Effect.mapError((error) => new Error(
      `Failed to install the agy plugin: ${errorText(error)}. Install it manually with: agy plugin install ${dir}`,
    )),
  );

  const next: AgyPluginStamp = {
    version,
    nodePath,
    dir,
    installedAt: yield* Clock.currentTimeMillis,
    ...(launchEnv ? { launchEnv } : {}),
  };
  const pending = path.join(dir, "installed.json");
  yield* fileIO(() => writeFile(pending, JSON.stringify(next), privateFile));
  yield* bridgePath(stampFile);
  yield* fileIO(() => rename(pending, stampFile));
  return { status: stale || listed ? "updated" : "installed", dir, version };
}, Effect.uninterruptible, (effect) => installs.withPermit(effect));

export function createAgyPluginInstaller(
  o: InstallerOptions & { notify: (msg: string) => void },
): Effect.Effect<Effect.Effect<void, Error>> {
  return ensureAgyPluginEffect(o).pipe(
    Effect.map(({ status }) => {
      if (status !== "current") o.notify(AGY_PLUGIN_NOTICE);
    }),
    Effect.cachedWithTTL((exit) => Exit.isSuccess(exit) ? Duration.infinity : 0),
  );
}
