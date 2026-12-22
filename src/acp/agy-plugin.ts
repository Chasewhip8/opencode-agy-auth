import { randomUUID } from "node:crypto";
import { existsSync } from "node:fs";
import { lstat, mkdir, mkdtemp, readFile, rename, rm, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { Clock, Duration, Effect, Exit, Predicate, Schema, Semaphore } from "effect";
import { defaultExec, execAgy, type ExecFn } from "./binary";
import {
  AGY_ACP_PROVIDER_ID,
  AGY_AGENT_NAME,
  AGY_PLUGIN_NAME,
  AGY_SIDE_AGENT_NAME,
  BRIDGE_SERVER_KEY,
  agyAcpDataDir,
} from "./constants";

export const AGY_PLUGIN_NOTICE =
  `${AGY_ACP_PROVIDER_ID} installed "${AGY_PLUGIN_NAME}" globally for agy (~/.gemini/config/plugins/). Remove it with: agy plugin uninstall ${AGY_PLUGIN_NAME}`;

const decodeManifest = Schema.decodeEffect(Schema.fromJsonString(Schema.Struct({
  name: Schema.Literal(AGY_PLUGIN_NAME),
  version: Schema.String.check(Schema.isPattern(/^\d+\.\d+\.\d+$/)),
})));

const Stamp = Schema.Struct({
  version: Schema.String,
  nodePath: Schema.String,
  dir: Schema.String,
  installedAt: Schema.Number,
  launchEnv: Schema.optionalKey(Schema.Record(Schema.String, Schema.String)),
});
export type AgyPluginStamp = typeof Stamp.Type;
const decodeStamp = Schema.decodeEffect(Schema.fromJsonString(Stamp));

// Otherwise the compiled host launches another OpenCode instance instead of the proxy.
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
const privateFile = { mode: 0o600, flag: "wx" };

const readTemplate = Effect.fnUntraced(function* (templateDir: string) {
  const read = Effect.fnUntraced(function* (name: string) {
    const file = path.join(templateDir, name);
    if (!(yield* bridgePath(file))?.isFile()) return yield* Effect.fail(new Error(`Missing bridge file: ${file}`));
    return yield* fileIO(() => readFile(file, "utf8"));
  });
  const manifest = yield* read("plugin.json");
  const { version } = yield* decodeManifest(manifest).pipe(
    Effect.mapError(() => new Error(`Invalid ${AGY_PLUGIN_NAME} manifest: ${templateDir}/plugin.json`)),
  );
  yield* bridgePath(path.join(templateDir, "agents"));
  const files: Record<string, string> = { "plugin.json": manifest };
  for (const name of [proxy, `agents/${AGY_AGENT_NAME}.md`, `agents/${AGY_SIDE_AGENT_NAME}.md`]) {
    files[name] = yield* read(name);
  }
  return { version, files };
});

function bridgeFiles(files: Record<string, string>, nodePath: string, env?: Record<string, string>) {
  return (dir: string) => {
    const bridge = { command: nodePath, args: [path.join(dir, proxy)], ...(env && { env }) };
    const config = { mcpServers: { [BRIDGE_SERVER_KEY]: bridge } };
    return Object.entries({ ...files, "mcp_config.json": `${JSON.stringify(config, null, 2)}\n` });
  };
}

const materialize = Effect.fnUntraced(function* (
  root: string, version: string, files: ReturnType<typeof bridgeFiles>,
) {
  yield* fileIO(() => mkdir(root, { recursive: true, mode: 0o700 }));
  const dir = path.join(root, `${version}-${randomUUID()}`);
  const staging = yield* Effect.acquireRelease(
    fileIO(() => mkdtemp(path.join(root, ".staging-"))),
    (owned, exit) => Exit.isFailure(exit)
      ? Effect.ignore(fileIO(() => rm(owned, { recursive: true, force: true })))
      : Effect.void,
  );
  yield* fileIO(() => mkdir(path.join(staging, "agents"), { mode: 0o700 }));
  for (const [name, content] of files(dir)) {
    yield* fileIO(() => writeFile(path.join(staging, name), content, privateFile));
  }
  yield* fileIO(() => rename(staging, dir));
  return dir;
}, Effect.scoped);

const matchesInstallation = Effect.fnUntraced(function* (
  root: string, { dir, version }: AgyPluginStamp, files: ReturnType<typeof bridgeFiles>,
) {
  if (path.dirname(dir) !== root || !path.basename(dir).startsWith(`${version}-`)) return false;
  if (!(yield* bridgePath(dir))?.isDirectory()) return false;
  if (!(yield* bridgePath(path.join(dir, "agents")))?.isDirectory()) return false;
  for (const [name, expected] of files(dir)) {
    const file = path.join(dir, name);
    const info = yield* bridgePath(file);
    if (!info?.isFile() || info.size !== Buffer.byteLength(expected)) return false;
    if ((yield* fileIO(() => readFile(file, "utf8"))) !== expected) return false;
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
  const templateDir = o.templateDir ?? (yield* Effect.try({ try: agyPluginTemplateDir, catch: (e) => new Error(errorText(e)) }));
  const template = yield* readTemplate(templateDir);
  const { version } = template;
  const files = bridgeFiles(template.files, nodePath, launchEnv);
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
  if (stamp && listed && !stale && (yield* matchesInstallation(root, stamp, files))) {
    if (pluginState === "enabled") return { status: "current", dir: stamp.dir, version };
    if (yield* Effect.isSuccess(plugin("enable", AGY_PLUGIN_NAME))) {
      return { status: "updated", dir: stamp.dir, version };
    }
  }

  const dir = yield* materialize(root, version, files);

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
