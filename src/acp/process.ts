import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { readFileSync } from "node:fs";
import path from "node:path";
import { PassThrough } from "node:stream";
import { fileURLToPath } from "node:url";
import { Deferred, Effect, Exit, Option, Schema, Scope } from "effect";
import {
  AGY_ADC_ENV,
  AGY_API_KEY_ENV,
  AGY_API_KEY_OVERRIDE_ENV,
  AGY_SPAWN_ARGS,
  BRIDGE_TOKEN_ENV,
  BRIDGE_URL_ENV,
  HANDOVER_TIMEOUT_MS,
  IDLE_TIMEOUT_MS,
  MODE_CONFIG_ID,
  RPC_CONTROL_TIMEOUT_MS,
  SESSION_CLOSE_TIMEOUT_MS,
  STARTUP_TIMEOUT_MS,
} from "./constants";
import { createAgyDebugLog } from "./debug";
import {
  type AcpInitializeResult,
  type AcpModelInfo,
  type AcpPermissionRequest,
  type AcpPromptCapabilities,
  type AcpSessionUpdate,
  type PromptResult,
  decodeInitialize,
  decodePermission,
  decodePrompt,
  decodeSelections,
  decodeUpdate,
  hasSessionId,
} from "./process-wire";
import { JsonRpcConnection, JsonRpcError } from "./rpc";

export type {
  AcpInitializeResult,
  AcpModelInfo,
  AcpPermissionOption,
  AcpPermissionRequest,
  AcpPromptCapabilities,
  AcpSessionUpdate,
  AcpToolCall,
  AcpUsage,
  PromptResult,
} from "./process-wire";

export type AgyAuthMethod = "oauth-personal" | "oauth-business" | "gemini-api-key" | "agent-platform";

export type AcpContentBlock =
  | { type: "text"; text: string }
  | { type: "image"; data: string; mimeType: string }
  | { type: "audio"; data: string; mimeType: string }
  | { type: "resource"; resource: { uri: string; mimeType: string; blob: string } };

function mediaNote(kind: string, mimeType: string): AcpContentBlock {
  return { type: "text", text: `[${kind} omitted: ${mimeType} not supported by this agy version]` };
}

/**
 * Replaces media blocks the agent did not advertise with short text notes. Images
 * stay as before when the agent reports no prompt capabilities (agy older than 1.5.27).
 */
export function fitPromptBlocks(blocks: AcpContentBlock[], caps: AcpPromptCapabilities | undefined): AcpContentBlock[] {
  return blocks.map((b) => {
    if (b.type === "image" && caps && caps.image === false) return mediaNote("image", b.mimeType);
    if (b.type === "audio" && caps?.audio !== true) return mediaNote("audio", b.mimeType);
    if (b.type === "resource" && caps?.embeddedContext !== true) return mediaNote("file", b.resource.mimeType);
    return b;
  });
}

export interface AgyProcessOptions {
  binaryPath: string;
  args?: readonly string[];
  cwd: string;
  env: NodeJS.ProcessEnv;
  startupTimeoutMs?: number;
  idleTimeoutMs?: number;
  controlTimeoutMs?: number;
  closeTimeoutMs?: number;
  authMethod?: AgyAuthMethod;
}

export interface NewSessionParams {
  cwd: string;
  systemPromptAppend?: string;
  modelId?: string;
}

export interface NewSessionResult {
  sessionId: string;
  models: AcpModelInfo[];
  currentModelId?: string;
}

export type AcpPermissionResponse = {
  outcome: { outcome: "selected"; optionId: string } | { outcome: "cancelled" };
};

export interface AgyExit {
  code: number | null;
  signal: string | null;
  stderrTail: string;
}

function sessionParams(p: NewSessionParams): Record<string, unknown> {
  const params: Record<string, unknown> = { cwd: p.cwd, mcpServers: [] };
  if (p.systemPromptAppend) {
    params._meta = { antigravity: { systemPrompt: { append: p.systemPromptAppend } } };
  }
  return params;
}

const STDERR_TAIL_BYTES = 4096;
const KILL_GRACE_MS = 2000;
const decodePackage = Schema.decodeUnknownOption(Schema.fromJsonString(Schema.Struct({ version: Schema.String })));

export function readPackageVersion(fromUrl: string = import.meta.url): string {
  try {
    let dir = path.dirname(fileURLToPath(fromUrl));
    for (let i = 0; i <= 4; i++) {
      try {
        const parsed = decodePackage(readFileSync(path.join(dir, "package.json"), "utf8"));
        if (Option.isSome(parsed) && parsed.value.version.trim()) return parsed.value.version.trim();
      } catch {
        // Walk up to the parent directory.
      }
      const parent = path.dirname(dir);
      if (parent === dir) break;
      dir = parent;
    }
  } catch {
    // Invalid module URL; fall back to default version.
  }
  return "0.0.0";
}

const CLIENT_VERSION = readPackageVersion();

/** Returns a copy of `base` carrying the credential agy should use for `authMethod`. */
export function applyAgyAuthEnv(
  base: NodeJS.ProcessEnv,
  o: { authMethod: AgyAuthMethod; apiKey?: string },
): NodeJS.ProcessEnv {
  const env: NodeJS.ProcessEnv = { ...base };
  if (o.authMethod === "gemini-api-key") {
    env[AGY_API_KEY_ENV] = o.apiKey;
    delete env[AGY_API_KEY_OVERRIDE_ENV];
  } else if (o.authMethod === "agent-platform") {
    env[AGY_ADC_ENV] = "true";
  }
  return env;
}

export function buildAgyEnv(
  base: NodeJS.ProcessEnv,
  o: { bridgeUrl?: string; bridgeToken?: string; authMethod: AgyAuthMethod; apiKey?: string },
): NodeJS.ProcessEnv {
  const env = applyAgyAuthEnv(base, o);
  if (o.bridgeUrl !== undefined) env[BRIDGE_URL_ENV] = o.bridgeUrl;
  else delete env[BRIDGE_URL_ENV];
  if (o.bridgeToken !== undefined) env[BRIDGE_TOKEN_ENV] = o.bridgeToken;
  else delete env[BRIDGE_TOKEN_ENV];
  return env;
}

/**
 * Maps legacy `oauth-business` to `oauth-personal` when agy's `initialize`
 * advertises unified Google login (`oauth-personal` without `oauth-business`,
 * agy >= 1.5.29). Leaves all other requests untouched.
 */
function resolveAuthMethod(
  requested: AgyAuthMethod | undefined,
  advertised: AcpInitializeResult["authMethods"],
): AgyAuthMethod | undefined {
  if (!requested) return undefined;
  if (requested === "oauth-business" && Array.isArray(advertised) && advertised.length > 0) {
    if (!advertised.some((m) => m.id === "oauth-business") && advertised.some((m) => m.id === "oauth-personal")) {
      return "oauth-personal";
    }
  }
  return requested;
}

/** The session exists. Replaying its history cannot fix a rejected model or mode. */
export class SessionSelectionError extends Error {
  readonly code: number | undefined;

  constructor(cause: Error) {
    super(cause.message, { cause });
    this.name = "SessionSelectionError";
    this.code = cause instanceof JsonRpcError ? cause.code : undefined;
  }
}

const stopChild = Effect.fnUntraced(function* (
  child: ChildProcessWithoutNullStreams,
  exited: Deferred.Deferred<AgyExit>,
) {
  for (const signal of ["SIGTERM", "SIGKILL"] as const) {
    if (Deferred.isDoneUnsafe(exited)) return;
    child.kill(signal);
    // Keep the finalizer masked: an interrupted startup must still await exit
    // or escalate to SIGKILL. The timeout races the wait in separate fibers.
    const exit = yield* Effect.timeoutOption(Deferred.await(exited), KILL_GRACE_MS);
    if (Option.isSome(exit)) return;
  }
  // A descendant can hold inherited descriptors open after the agent itself died.
  child.stdin.destroy();
  child.stdout.destroy();
  child.stderr.destroy();
  child.unref();
});

export class AgyAcpProcess {
  initializeResult: AcpInitializeResult = {};
  readonly exited: Promise<AgyExit>;

  private readonly conn: JsonRpcConnection;
  private readonly controlTimeoutMs: number;
  private readonly closeTimeoutMs: number;
  private readonly idleTimeoutMs: number;
  private readonly updateHandlers = new Map<string, Set<(u: AcpSessionUpdate) => void>>();
  private permissionHandler?: (r: AcpPermissionRequest) => AcpPermissionResponse | Promise<AcpPermissionResponse>;
  private idleTimer?: ReturnType<typeof setTimeout>;
  private inflightPrompts = 0;
  private disposePromise?: Promise<void>;

  private constructor(
    opts: AgyProcessOptions,
    private readonly scope: Scope.Closeable,
    child: ChildProcessWithoutNullStreams,
    exited: Deferred.Deferred<AgyExit>,
  ) {
    this.idleTimeoutMs = opts.idleTimeoutMs ?? IDLE_TIMEOUT_MS;
    this.controlTimeoutMs = opts.controlTimeoutMs ?? RPC_CONTROL_TIMEOUT_MS;
    this.closeTimeoutMs = opts.closeTimeoutMs ?? SESSION_CLOSE_TIMEOUT_MS;
    this.exited = Effect.runPromise(Deferred.await(exited));

    // Opt-in diagnostics (AGY_ACP_DEBUG=1). Never logs the environment; known secrets are redacted.
    const debug = createAgyDebugLog(opts.env, [
      opts.env[BRIDGE_TOKEN_ENV], opts.env[AGY_API_KEY_ENV], opts.env[AGY_API_KEY_OVERRIDE_ENV],
    ]);
    debug?.(
      "spawn",
      `pid=${child.pid ?? "none"} binary=${opts.binaryPath} args=${JSON.stringify(opts.args ?? AGY_SPAWN_ARGS)} cwd=${opts.cwd}`,
    );

    let stderrTail = "";
    let partialLine: string | undefined = "";
    child.stderr.setEncoding("utf8");
    child.stderr.on("data", (chunk: string) => {
      stderrTail = (stderrTail + chunk).slice(-STDERR_TAIL_BYTES);
      if (!debug) return;
      // A secret may straddle data events. Redact whole lines, without retaining
      // an unbounded partial line from a misbehaving agent.
      const lines = chunk.split("\n");
      for (const [i, line] of lines.entries()) {
        if (partialLine !== undefined) {
          partialLine = partialLine.length + line.length > STDERR_TAIL_BYTES ? undefined : partialLine + line;
        }
        if (i < lines.length - 1) {
          debug("stderr", partialLine?.trimEnd() ?? "[long line omitted]");
          partialLine = "";
        }
      }
    });

    // Wait for child.close rather than stdout EOF so pending requests see stderr and the exit code.
    const input = new PassThrough();
    child.stdout.pipe(input, { end: false });
    // A write already queued when the scope closes can still emit EPIPE after
    // the connection has detached its listeners. The process owns this pipe.
    child.stdin.on("error", () => {});
    this.conn = new JsonRpcConnection(
      input,
      child.stdin,
      debug ? (direction, line) => debug(direction === "out" ? "rpc>" : "rpc<", line) : undefined,
    );

    child.once("error", (err) => {
      debug?.("error", err.message);
      Deferred.doneUnsafe(exited, Effect.succeed({ code: null, signal: null, stderrTail }));
      this.conn.close(err);
    });
    child.once("close", (code, signal) => {
      if (partialLine !== "") debug?.("stderr", partialLine?.trimEnd() ?? "[long line omitted]");
      debug?.("exit", `code=${code ?? "null"} signal=${signal ?? "none"}`);
      const detail = stderrTail.trim();
      Deferred.doneUnsafe(exited, Effect.succeed({ code, signal, stderrTail }));
      this.conn.close(new Error(
        `agy acp exited (code ${code ?? "null"}, signal ${signal ?? "none"})${detail ? `: ${detail}` : ""}`,
      ));
    });

    this.conn.onNotification("session/update", (params) => {
      this.touch();
      const decoded = decodeUpdate(params);
      if (Option.isNone(decoded)) return;
      const handlers = this.updateHandlers.get(decoded.value.sessionId);
      if (!handlers) return;
      for (const handler of [...handlers]) {
        try {
          handler(decoded.value.update);
        } catch {
          // A faulty handler must not break routing.
        }
      }
    });
    this.conn.onRequest("session/request_permission", (params) => {
      this.touch();
      const decoded = decodePermission(params);
      if (Option.isNone(decoded)) return { outcome: { outcome: "cancelled" } };
      const request = decoded.value;
      if (this.permissionHandler) return this.permissionHandler(request);
      const reject = request.options.find((o) => o.kind === "reject_once");
      if (reject) return { outcome: { outcome: "selected", optionId: reject.optionId } };
      return { outcome: { outcome: "cancelled" } };
    });
  }

  static start(opts: AgyProcessOptions): Effect.Effect<AgyAcpProcess, Error> {
    // Each execution owns a fresh scope. Mask the spawn/listener handoff, but
    // allow interruption throughout the handshake, even inside acquireRelease.
    return Effect.flatMap(Scope.make(), (scope) =>
      AgyAcpProcess.startInScope(opts, scope).pipe(
        Scope.provide(scope),
        Effect.uninterruptible,
        Effect.onError((cause) => Scope.close(scope, Exit.failCause(cause))),
      ),
    );
  }

  private static readonly startInScope = Effect.fnUntraced(
    function* (opts: AgyProcessOptions, scope: Scope.Closeable) {
      const exited = yield* Deferred.make<AgyExit>();
      const child = yield* Effect.acquireRelease(
        Effect.try({
          try: () => spawn(opts.binaryPath, [...(opts.args ?? AGY_SPAWN_ARGS)], {
            cwd: opts.cwd,
            env: opts.env,
            stdio: ["pipe", "pipe", "pipe"],
            shell: false,
            windowsHide: true,
          }),
          catch: (err) => err instanceof Error ? err : new Error(String(err)),
        }),
        (child) => stopChild(child, exited),
      );
      const proc = new AgyAcpProcess(opts, scope, child, exited);
      yield* Effect.addFinalizer(() => Effect.sync(() => {
        if (proc.idleTimer) clearTimeout(proc.idleTimer);
        proc.updateHandlers.clear();
        proc.conn.close();
      }));
      const startupMs = opts.startupTimeoutMs ?? STARTUP_TIMEOUT_MS;
      yield* Effect.gen(function* () {
        const result = yield* proc.conn.request("initialize", {
          protocolVersion: 1,
          clientCapabilities: {},
          clientInfo: { name: "opencode-agy-acp", version: CLIENT_VERSION },
        });
        proc.initializeResult = yield* decodeInitialize(result);
        const methodId = resolveAuthMethod(opts.authMethod, proc.initializeResult.authMethods);
        if (methodId) yield* proc.conn.request("authenticate", { methodId });
      }).pipe(
        Effect.timeoutOrElse({
          duration: startupMs,
          orElse: () => Effect.fail(new Error(`agy acp did not start within ${startupMs}ms`)),
        }),
        Effect.interruptible,
      );
      proc.touch();
      // A broken stdin can close the transport while the child is still running.
      void proc.conn.closed.then(() => proc.dispose());
      return proc;
    },
  );

  get connectionClosed(): boolean {
    return this.conn.isClosed;
  }

  get supportsFork(): boolean {
    return this.initializeResult.agentCapabilities?.sessionCapabilities?.fork != null;
  }

  touch(): void {
    if (this.idleTimer) clearTimeout(this.idleTimer);
    if (this.conn.isClosed || this.disposePromise) return;
    this.idleTimer = setTimeout(() => {
      if (this.inflightPrompts > 0) {
        this.touch();
        return;
      }
      void this.dispose();
    }, this.idleTimeoutMs);
    this.idleTimer.unref?.();
  }

  private rpc(method: string, params: unknown, timeoutMs = this.controlTimeoutMs) {
    const prompt = method === "session/prompt";
    return Effect.acquireUseRelease(
      Effect.sync(() => {
        if (prompt) this.inflightPrompts++;
        this.touch();
      }),
      () => this.conn.request(method, params, prompt ? {} : { timeoutMs }),
      () => Effect.sync(() => {
        if (prompt) this.inflightPrompts--;
        this.touch();
      }),
    );
  }

  newSession(p: NewSessionParams): Effect.Effect<NewSessionResult, Error> {
    return this.openSession({ method: "session/new" }, p);
  }

  /**
   * Reattaches a session agy persisted earlier (`session/resume` replays no history and keeps the
   * prompt cache). Rejects when agy no longer knows the session.
   */
  resumeSession(sessionId: string, p: NewSessionParams): Effect.Effect<NewSessionResult, Error> {
    return this.openSession({ method: "session/resume", sessionId }, p);
  }

  /**
   * Forks a persisted agy session into a new session UUID that starts with a copy of its
   * structured history. Rejects when agy does not know the source session or returns no id.
   */
  forkSession(sourceSessionId: string, p: NewSessionParams): Effect.Effect<NewSessionResult, Error> {
    return this.openSession({ method: "session/fork", sessionId: sourceSessionId }, p);
  }

  private readonly openSession = Effect.fnUntraced(
    { self: this },
    function* (
      action: { method: "session/new" } | { method: "session/resume" | "session/fork"; sessionId: string },
      p: NewSessionParams,
    ) {
      const params = sessionParams(p);
      if (action.method !== "session/new") params.sessionId = action.sessionId;
      const res = yield* this.rpc(action.method, params);
      let sessionId: string;
      if (action.method === "session/resume") sessionId = action.sessionId;
      else if (hasSessionId(res)) sessionId = res.sessionId;
      else return yield* Effect.fail(new Error(`agy ${action.method} returned no sessionId`));

      const selections = this.applySelections(sessionId, res ?? {}, p);
      return yield* action.method === "session/new"
        ? selections
        : Effect.mapError(selections, (cause) => new SessionSelectionError(cause));
    },
  );

  setModel(sessionId: string, modelId: string): Effect.Effect<void, Error> {
    return Effect.asVoid(this.rpc("session/set_model", { sessionId, modelId }));
  }

  private readonly applySelections = Effect.fnUntraced(
    { self: this },
    function* (sessionId: string, raw: unknown, p: NewSessionParams) {
      const res = yield* decodeSelections(raw);
      let currentModelId = res.models?.currentModelId;
      if (p.modelId && p.modelId !== currentModelId) {
        yield* this.setModel(sessionId, p.modelId);
        currentModelId = p.modelId;
      }
      const currentMode = res.modes?.currentModeId
        ?? res.configOptions?.find((option) => option.id === MODE_CONFIG_ID)?.currentValue;
      if (currentMode !== undefined && currentMode !== "default") {
        yield* this.rpc("session/set_config_option", { sessionId, configId: MODE_CONFIG_ID, value: "default" });
      }
      return {
        sessionId,
        models: res.models?.availableModels ?? [],
        ...(currentModelId === undefined ? {} : { currentModelId }),
      };
    },
  );

  prompt(sessionId: string, blocks: AcpContentBlock[]): Effect.Effect<PromptResult, Error> {
    return Effect.suspend(() => {
      const prompt = fitPromptBlocks(blocks, this.initializeResult.agentCapabilities?.promptCapabilities);
      return Effect.flatMap(this.rpc("session/prompt", { sessionId, prompt }), decodePrompt);
    });
  }

  cancel(sessionId: string): void {
    this.touch();
    this.conn.notify("session/cancel", { sessionId });
  }

  closeSession(sessionId: string): Effect.Effect<void, Error> {
    return Effect.suspend(() => {
      this.updateHandlers.delete(sessionId);
      // Best effort: the session may already be gone.
      return Effect.ignore(this.rpc("session/close", { sessionId }, this.closeTimeoutMs));
    });
  }

  onUpdate(sessionId: string, handler: (u: AcpSessionUpdate) => void): () => void {
    let set = this.updateHandlers.get(sessionId);
    if (!set) {
      set = new Set();
      this.updateHandlers.set(sessionId, set);
    }
    set.add(handler);
    return () => {
      set.delete(handler);
    };
  }

  onPermissionRequest(
    handler: (r: AcpPermissionRequest) => AcpPermissionResponse | Promise<AcpPermissionResponse>,
  ): void {
    this.permissionHandler = handler;
  }

  dispose(): Promise<void> {
    this.disposePromise ??= Effect.runPromise(Scope.close(this.scope, Exit.void));
    return this.disposePromise;
  }
}

export interface PoolEntry {
  readonly fingerprint?: string;
  dispose(): Promise<void>;
  /** Optional: called once the entry can no longer serve requests; the pool then drops it. */
  onDead?(listener: () => void): void;
}

interface Slot<T> {
  fingerprint: string;
  promise: Promise<T>;
  value?: T;
}

export class AgyProcessPool<T extends PoolEntry> {
  private readonly slots = new Map<string, Slot<T>>();

  acquire(key: string, fingerprint: string, create: () => Promise<T>): Promise<T> {
    const existing = this.slots.get(key);
    if (existing && existing.fingerprint === fingerprint) return existing.promise;

    const ready = existing ? existing.promise.then((v) => v.dispose(), () => {}) : Promise.resolve();
    const slot: Slot<T> = {
      fingerprint,
      promise: ready.then(create).then((value) => {
        slot.value = value;
        slot.fingerprint = value.fingerprint ?? fingerprint;
        value.onDead?.(() => {
          if (this.slots.get(key) === slot) this.slots.delete(key);
        });
        return value;
      }),
    };
    this.slots.set(key, slot);
    slot.promise.catch(() => {
      if (this.slots.get(key) === slot) this.slots.delete(key);
    });
    return slot.promise;
  }

  get(key: string): T | undefined {
    return this.slots.get(key)?.value;
  }

  async release(key: string): Promise<void> {
    const slot = this.slots.get(key);
    if (!slot) return;
    this.slots.delete(key);
    await slot.promise.then((v) => v.dispose(), () => {});
  }

  async disposeAll(): Promise<void> {
    await Promise.all([...this.slots.keys()].map((key) => this.release(key)));
  }
}

export interface PoolAttachment<T extends PoolEntry> {
  readonly pool: AgyProcessPool<T>;
  detach(immediate?: boolean): Promise<void>;
}

/**
 * Ref-counted owner registry for a shared `AgyProcessPool`. Keeps warm
 * processes alive for `handoverMs` after the last non-immediate detach so
 * plugin reloads can adopt them, while `detach(true)` disposes immediately
 * once no other owner remains attached.
 */
export class AgyProcessPoolRegistry<T extends PoolEntry> {
  readonly pool = new AgyProcessPool<T>();
  private owners = 0;
  private handoverTimer: ReturnType<typeof setTimeout> | undefined;
  private activeDispose: Promise<void> | undefined;
  private attachEpoch = 0;

  constructor(private readonly handoverMs: number = HANDOVER_TIMEOUT_MS) {}

  attach(): PoolAttachment<T> {
    this.cancelHandover();
    this.owners++;
    this.attachEpoch++;
    let detached = false;
    let handoverEpoch: number | undefined;
    let immediatePromise: Promise<void> | undefined;

    return {
      pool: this.pool,
      detach: (immediate = false): Promise<void> => {
        if (!detached) {
          detached = true;
          this.owners--;
          if (this.owners > 0) {
            if (immediate) immediatePromise = Promise.resolve();
            return Promise.resolve();
          }
          if (immediate) {
            this.cancelHandover();
            immediatePromise = this.disposePool();
            return immediatePromise;
          }
          handoverEpoch = this.attachEpoch;
          this.armHandover();
          return Promise.resolve();
        }

        if (!immediate) return Promise.resolve();
        if (immediatePromise) return immediatePromise;

        if (handoverEpoch !== undefined && handoverEpoch === this.attachEpoch && this.owners === 0) {
          this.cancelHandover();
          immediatePromise = this.disposePool();
          return immediatePromise;
        }
        return Promise.resolve();
      },
    };
  }

  private disposePool(): Promise<void> {
    const prev = this.activeDispose;
    const current = this.pool.disposeAll();
    const combined = prev ? Promise.all([prev.catch(() => {}), current]).then(() => {}) : current;
    const tracked: Promise<void> = combined.finally(() => {
      if (this.activeDispose === tracked) this.activeDispose = undefined;
    });
    this.activeDispose = tracked;
    return tracked;
  }

  private armHandover(): void {
    this.handoverTimer = setTimeout(() => {
      this.handoverTimer = undefined;
      void this.disposePool().catch(() => {});
    }, this.handoverMs);
    this.handoverTimer.unref?.();
  }

  private cancelHandover(): void {
    if (!this.handoverTimer) return;
    clearTimeout(this.handoverTimer);
    this.handoverTimer = undefined;
  }
}
