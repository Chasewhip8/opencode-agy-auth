import { Effect, Exit, Option, Scope } from "effect";
import { version } from "../../../package.json" with { type: "json" };
import {
  IDLE_TIMEOUT_MS,
  MODE_CONFIG_ID,
  RPC_CONTROL_TIMEOUT_MS,
  SESSION_CLOSE_TIMEOUT_MS,
  STARTUP_TIMEOUT_MS,
} from "../constants";
import type { AgyAuthMethod } from "./env";
import { type JsonRpcConnection, JsonRpcError } from "./rpc";
import { type AgyExit, type AgySpawnOptions, acquireTransport } from "./transport";
import {
  type AcpContentBlock,
  type AcpInitializeResult,
  type AcpModelInfo,
  type AcpPermissionRequest,
  type AcpPermissionResponse,
  type AcpSessionUpdate,
  decodeInitialize,
  decodePermission,
  decodePrompt,
  decodeSelections,
  decodeUpdate,
  fitPromptBlocks,
  hasSessionId,
  type PromptResult,
} from "./wire";

export interface AgyProcessOptions extends AgySpawnOptions {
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

type SessionAction = { method: "session/new" } | { method: "session/resume" | "session/fork"; sessionId: string };

function sessionParams(action: SessionAction, { cwd, systemPromptAppend }: NewSessionParams) {
  const params: Record<string, unknown> = { cwd, mcpServers: [] };
  if (systemPromptAppend) {
    params._meta = { antigravity: { systemPrompt: { append: systemPromptAppend } } };
  }
  if (action.method !== "session/new") params.sessionId = action.sessionId;
  return params;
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

export class StartupTimeout extends Error {
  constructor(
    readonly phase: "initialize" | "authenticate",
    timeoutMs: number,
  ) {
    super(`agy acp did not start within ${timeoutMs}ms (waiting for ${phase})`);
    this.name = "StartupTimeout";
  }
}

const initialize = Effect.fnUntraced(function* (conn: JsonRpcConnection) {
  const result = yield* conn.request("initialize", {
    protocolVersion: 1,
    clientCapabilities: {},
    clientInfo: { name: "opencode-agy-acp", version },
  });
  return yield* decodeInitialize(result);
});

function loginMethod(authMethod: AgyAuthMethod, { authMethods: methods }: AcpInitializeResult) {
  // agy 1.5.29 unified both Google logins under oauth-personal.
  const unifiedLogin =
    authMethod === "oauth-business" &&
    methods?.some((method) => method.id === "oauth-personal") &&
    !methods.some((method) => method.id === "oauth-business");
  return unifiedLogin ? "oauth-personal" : authMethod;
}

type UpdateHandler = (update: AcpSessionUpdate) => void;
type PermissionHandler = (request: AcpPermissionRequest) => AcpPermissionResponse | Promise<AcpPermissionResponse>;

export class AgyAcpProcess {
  initializeResult: AcpInitializeResult = {};

  private readonly controlTimeoutMs: number;
  private readonly closeTimeoutMs: number;
  private readonly idleTimeoutMs: number;
  private readonly updateHandlers = new Map<string, Set<UpdateHandler>>();
  private permissionHandler?: PermissionHandler;
  private idleTimer?: ReturnType<typeof setTimeout>;
  private inflightPrompts = 0;
  private disposePromise?: Promise<void>;

  private constructor(
    opts: AgyProcessOptions,
    private readonly scope: Scope.Closeable,
    private readonly conn: JsonRpcConnection,
    readonly exited: Promise<AgyExit>,
  ) {
    this.idleTimeoutMs = opts.idleTimeoutMs ?? IDLE_TIMEOUT_MS;
    this.controlTimeoutMs = opts.controlTimeoutMs ?? RPC_CONTROL_TIMEOUT_MS;
    this.closeTimeoutMs = opts.closeTimeoutMs ?? SESSION_CLOSE_TIMEOUT_MS;

    conn.onNotification("session/update", (params) => {
      this.touch();
      const decoded = decodeUpdate(params);
      if (Option.isNone(decoded)) return;
      const handlers = this.updateHandlers.get(decoded.value.sessionId);
      if (!handlers) return;
      for (const handler of [...handlers]) {
        try {
          handler(decoded.value.update);
        } catch {}
      }
    });
    conn.onRequest("session/request_permission", (params) => {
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
    // Interruption between spawn and listener setup would leave an untracked child.
    return Effect.flatMap(Scope.make(), (scope) =>
      AgyAcpProcess.startInScope(opts, scope).pipe(
        Scope.provide(scope),
        Effect.uninterruptible,
        Effect.onError((cause) => Scope.close(scope, Exit.failCause(cause))),
      ),
    );
  }

  private static readonly startInScope = Effect.fnUntraced(function* (opts: AgyProcessOptions, scope: Scope.Closeable) {
    const { conn, exited } = yield* acquireTransport(opts);
    const proc = new AgyAcpProcess(opts, scope, conn, exited);
    yield* Effect.addFinalizer(() =>
      Effect.sync(() => {
        if (proc.idleTimer) clearTimeout(proc.idleTimer);
        proc.updateHandlers.clear();
      }),
    );

    const startupMs = opts.startupTimeoutMs ?? STARTUP_TIMEOUT_MS;
    let phase: StartupTimeout["phase"] = "initialize";
    proc.initializeResult = yield* Effect.gen(function* () {
      const initialized = yield* initialize(conn);
      if (opts.authMethod) {
        phase = "authenticate";
        yield* conn.request("authenticate", { methodId: loginMethod(opts.authMethod, initialized) });
      }
      return initialized;
    }).pipe(
      Effect.timeoutOrElse({
        duration: startupMs,
        orElse: () => Effect.fail(new StartupTimeout(phase, startupMs)),
      }),
      Effect.interruptible,
    );
    proc.touch();
    // A broken stdin can close the transport while the child is still running.
    void conn.closed.then(() => proc.dispose());
    return proc;
  });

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
      () =>
        Effect.sync(() => {
          if (prompt) this.inflightPrompts--;
          this.touch();
        }),
    );
  }

  newSession(p: NewSessionParams): Effect.Effect<NewSessionResult, Error> {
    return this.openSession({ method: "session/new" }, p);
  }

  // agy resumes without replaying history, preserving the prompt cache.
  resumeSession(sessionId: string, p: NewSessionParams): Effect.Effect<NewSessionResult, Error> {
    return this.openSession({ method: "session/resume", sessionId }, p);
  }

  forkSession(sourceSessionId: string, p: NewSessionParams): Effect.Effect<NewSessionResult, Error> {
    return this.openSession({ method: "session/fork", sessionId: sourceSessionId }, p);
  }

  private readonly openSession = Effect.fnUntraced(
    { self: this },
    function* (action: SessionAction, p: NewSessionParams) {
      const res = yield* this.rpc(action.method, sessionParams(action, p));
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
      const currentMode =
        res.modes?.currentModeId ?? res.configOptions?.find((option) => option.id === MODE_CONFIG_ID)?.currentValue;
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
      return Effect.ignore(this.rpc("session/close", { sessionId }, this.closeTimeoutMs));
    });
  }

  onUpdate(sessionId: string, handler: UpdateHandler): () => void {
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

  onPermissionRequest(handler: PermissionHandler): void {
    this.permissionHandler = handler;
  }

  dispose(): Promise<void> {
    this.disposePromise ??= Effect.runPromise(Scope.close(this.scope, Exit.void));
    return this.disposePromise;
  }
}
