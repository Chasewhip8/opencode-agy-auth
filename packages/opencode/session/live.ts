import { Effect, Exit, Fiber, Option, Scope } from "effect";
import { type AgyCredentials, buildAgyEnv } from "../acp/env";
import type { PoolEntry, ProcessPool } from "../acp/pool";
import { AgyAcpProcess, type NewSessionParams, SessionSelectionError } from "../acp/process";
import { JsonRpcError } from "../acp/rpc";
import type {
  AcpContentBlock,
  AcpModelInfo,
  AcpPermissionRequest,
  AcpPermissionResponse,
  AcpToolCall,
} from "../acp/wire";
import { PendingTools } from "../bridge/pending";
import { decidePermission } from "../bridge/permission";
import { type BridgeToolDef, McpBridge } from "../bridge/server";
import {
  AGY_SIDE_SPAWN_ARGS,
  BRIDGE_CONNECT_TIMEOUT_MS,
  CANCEL_SETTLE_TIMEOUT_MS,
  CANCELLED_TEXT,
  MCP_SOFT_TIMEOUT_MS,
  STARTUP_TIMEOUT_MS,
} from "../constants";
import { AgyAcpError, BRIDGE_NOT_CONNECTED_TEXT, classifyAgyError } from "../errors";
import type { SessionRecord, SessionStoreLike } from "./record";
import { LiveTurn } from "./turn";
import { contextLimit, SessionUsage } from "./usage";

export type AgyAuth = AgyCredentials & {
  /** Non-secret: used in persisted session fingerprints and auth tags. */
  identity: string;
  epoch?: number;
};

export interface SessionDependencies {
  pool: ProcessPool<LiveSession>;
  store: SessionStoreLike;
  cwd: string;
  resolveCwd?: (sessionID: string) => Effect.Effect<string | undefined, Error>;
  env: NodeJS.ProcessEnv;
  auth: () => Effect.Effect<AgyAuth, Error>;
  ensurePlugin: () => Effect.Effect<string, Error>;
  onModels?: (models: AcpModelInfo[], auth: AgyAuth) => void;
  onContextLimit?: (modelId: string, size: number, auth: AgyAuth) => void;
  onAuthStatus?: (failure: string | undefined, auth: AgyAuth) => void;
  log: (level: "info" | "warn" | "error", msg: string) => void;
  bridgeConnectTimeoutMs?: number;
  softTimeoutMs?: number;
  cancelSettleTimeoutMs?: number;
  idleTimeoutMs?: number;
  controlTimeoutMs?: number;
  now?: () => number;
}

/** A warm process can outlive the account that started it. */
export type ReportContextLimit = (modelId: string, size: number) => void;

export type SessionStart = { kind: "new" } | { kind: "resume" | "fork"; record: SessionRecord };

export type LiveSessionConfig = {
  fingerprint: string;
  session: NewSessionParams;
  auth: AgyAuth;
} & (
  | { role: "side" }
  | {
      role: "primary";
      key: string;
      tools: BridgeToolDef[];
      /** A pre-variant identity is valid only while restoring the original history. */
      fresh?: { fingerprint: string; session: NewSessionParams };
    }
);

function mergeCall(previous: AcpToolCall | undefined, update: AcpToolCall): AcpToolCall {
  const defined = Object.fromEntries(Object.entries(update).filter(([, value]) => value !== undefined));
  return { ...previous, ...defined, toolCallId: update.toolCallId };
}

function missingSession(error: Error): boolean {
  // A selection error means agy already attached, even if the RPC code matches.
  if (error instanceof SessionSelectionError || !(error instanceof JsonRpcError)) return false;
  return (
    error.code === -32601 ||
    error.code === -32002 ||
    /\b(?:unknown|missing|expired|deleted) session\b|\bsession\b.*\b(?:not found|does not exist|expired|unsupported|not supported)\b/i.test(
      error.message,
    )
  );
}

export class LiveSession implements PoolEntry {
  agySessionId: string | undefined;
  currentModelId: string | undefined;
  turn: LiveTurn | undefined;
  busy = false;
  dead = false;
  record: SessionRecord | undefined;
  /** Startup can finish after the first caller aborts, leaving sync to the next caller. */
  initialSync: "replay" | "recover-pending" | undefined;
  turnSeq = 0;
  private deferredBlocks: AcpContentBlock[] = [];
  private readonly toolCalls = new Map<string, AcpToolCall>();
  private readonly deadListeners: Array<() => void> = [];
  readonly usage: SessionUsage;

  get fingerprint(): string {
    return this.config.fingerprint;
  }

  private constructor(
    private readonly scope: Scope.Closeable,
    readonly proc: AgyAcpProcess,
    readonly bridge: McpBridge | undefined,
    readonly pending: PendingTools,
    readonly config: LiveSessionConfig,
    private readonly log: SessionDependencies["log"],
    now?: () => number,
  ) {
    this.usage = new SessionUsage(now);
    void proc.exited.then(() => {
      this.dead = true;
      this.pending.rejectAll(CANCELLED_TEXT);
      this.turn?.detachAbort?.();
      // Interrupting the prompt first would hide the crash and its stderr.
      Effect.runFork(Effect.andThen(this.turn?.done ?? Effect.void, Scope.close(scope, Exit.void)));
      for (const listener of this.deadListeners.splice(0)) listener();
    });
    proc.onPermissionRequest((req) => this.onPermission(req));
  }

  // Startup is shared; the slot, not the stream waiting for it, owns the scope.
  static readonly create = Effect.fn("LiveSession.create")(function* (
    deps: SessionDependencies,
    config: LiveSessionConfig,
    start: SessionStart,
    startupTimeoutMs = STARTUP_TIMEOUT_MS,
  ) {
    const scope = yield* Scope.make();
    return yield* LiveSession.start(deps, config, start, scope, startupTimeoutMs).pipe(
      Scope.provide(scope),
      Effect.onError((cause) => Scope.close(scope, Exit.failCause(cause))),
    );
  });

  private static readonly start = Effect.fnUntraced(function* (
    deps: SessionDependencies,
    config: LiveSessionConfig,
    start: SessionStart,
    scope: Scope.Closeable,
    startupTimeoutMs: number,
  ) {
    const binaryPath = yield* deps
      .ensurePlugin()
      .pipe(
        Effect.mapError((error) =>
          error instanceof AgyAcpError
            ? error
            : new AgyAcpError("plugin_install", `agy plugin install failed: ${error.message}`),
        ),
      );
    let live: LiveSession | undefined;
    const pending = new PendingTools({
      softTimeoutMs: deps.softTimeoutMs ?? MCP_SOFT_TIMEOUT_MS,
      onClaim: (id) => live?.turn?.park(id),
    });
    const bridge =
      config.role === "side"
        ? undefined
        : yield* McpBridge.acquire({
            tools: config.tools,
            pending,
            log: (m) => deps.log("warn", m),
          });
    const reportAuthFailure = (error: Error) =>
      Effect.sync(() => {
        const failure = classifyAgyError(error instanceof SessionSelectionError ? error.cause : error);
        if (failure.code === "auth_required") deps.onAuthStatus?.(failure.message, config.auth);
      });
    const proc = yield* Effect.acquireRelease(
      AgyAcpProcess.start({
        binaryPath,
        ...(config.role === "side" && { args: AGY_SIDE_SPAWN_ARGS }),
        cwd: config.session.cwd,
        env: buildAgyEnv(deps.env, config.auth, bridge),
        authMethod: config.auth.method,
        startupTimeoutMs,
        ...(deps.idleTimeoutMs !== undefined && { idleTimeoutMs: deps.idleTimeoutMs }),
        ...(deps.controlTimeoutMs !== undefined && { controlTimeoutMs: deps.controlTimeoutMs }),
      }).pipe(Effect.tapError(reportAuthFailure)),
      (proc) => Effect.promise(() => proc.dispose()),
    );
    live = new LiveSession(scope, proc, bridge, pending, config, deps.log, deps.now);
    const models = yield* live.startSession(start).pipe(Effect.tapError(reportAuthFailure));
    deps.onAuthStatus?.(undefined, config.auth);
    deps.onModels?.(models, config.auth);
    if (config.role === "primary" && config.tools.length && bridge) {
      const connected = yield* bridge.awaitClient(deps.bridgeConnectTimeoutMs ?? BRIDGE_CONNECT_TIMEOUT_MS);
      if (!connected) return yield* Effect.fail(new AgyAcpError("bridge_unreachable", BRIDGE_NOT_CONNECTED_TEXT));
    }
    return live;
  });

  onDead(listener: () => void): void {
    if (this.dead) listener();
    else this.deadListeners.push(listener);
  }

  deferBlocks(blocks: AcpContentBlock[]): void {
    if (blocks.length > 0) this.deferredBlocks.push(...blocks);
  }

  takeDeferredBlocks(): AcpContentBlock[] {
    return this.deferredBlocks.splice(0);
  }

  readonly close = Effect.fnUntraced(function* (this: LiveSession) {
    this.toolCalls.clear();
    this.deferredBlocks.length = 0;
    this.pending.rejectAll(CANCELLED_TEXT);
    this.pending.takeLateResults();
    const prev = this.agySessionId;
    this.agySessionId = undefined;
    this.currentModelId = undefined;
    this.record = undefined;
    this.initialSync = undefined;
    this.usage.reset();
    if (prev) yield* this.proc.closeSession(prev);
  });

  readonly open = Effect.fnUntraced(function* (this: LiveSession) {
    yield* this.close();
    if (this.config.role === "primary" && this.config.fresh) {
      this.config.session = this.config.fresh.session;
      this.config.fingerprint = this.config.fresh.fingerprint;
      delete this.config.fresh;
    }
    const res = yield* this.proc.newSession(this.config.session);
    this.agySessionId = res.sessionId;
    this.currentModelId = res.currentModelId ?? this.config.session.modelId;
    return res.models;
  });

  readonly startSession = Effect.fnUntraced(function* (this: LiveSession, start: SessionStart) {
    if (start.kind !== "new" && start.record.agySessionId) {
      const res = yield* this.restore(start.kind, start.record.agySessionId);
      if (res) {
        this.agySessionId = res.sessionId;
        this.currentModelId = res.currentModelId ?? this.config.session.modelId;
        if (this.config.role === "primary") {
          this.record = start.kind === "fork" ? { ...start.record, agySessionId: res.sessionId } : start.record;
          if (start.kind === "resume" && start.record.pendingTurn) this.initialSync = "recover-pending";
        }
        return res.models;
      }
    }
    const models = yield* this.open();
    this.initialSync = "replay";
    return models;
  });

  private readonly restore = Effect.fnUntraced(function* (
    this: LiveSession,
    mode: "resume" | "fork",
    sessionId: string,
  ) {
    if (mode === "fork") {
      if (!this.proc.supportsFork) return undefined;
      yield* this.close();
    }
    const restore =
      mode === "resume"
        ? this.proc.resumeSession(sessionId, this.config.session)
        : this.proc.forkSession(sessionId, this.config.session);
    return yield* restore.pipe(
      Effect.catchIf(
        (error) => !this.dead && !this.proc.connectionClosed && missingSession(error),
        (error) =>
          Effect.sync(() => {
            this.log("warn", `agy session/${mode} failed, opening a new session: ${error.message}`);
            return undefined;
          }),
      ),
    );
  });

  readonly selectModel = Effect.fnUntraced(function* (this: LiveSession, modelId: string, report?: ReportContextLimit) {
    const sessionId = this.agySessionId;
    if (!sessionId || this.currentModelId === modelId) {
      this.config.session.modelId = modelId;
      return;
    }
    let observedSize: number | undefined;
    const unsubscribe = this.proc.onUpdate(sessionId, (u) => {
      const size = contextLimit(u);
      if (size !== undefined) observedSize = size;
    });
    yield* this.proc.setModel(sessionId, modelId).pipe(Effect.ensuring(Effect.sync(unsubscribe)));
    this.config.session.modelId = modelId;
    this.currentModelId = modelId;
    if (observedSize !== undefined) report?.(modelId, observedSize);
  });

  private onPermission(req: AcpPermissionRequest): AcpPermissionResponse {
    const id = req.toolCall?.toolCallId;
    const toolCall = mergeCall(this.toolCalls.get(id), req.toolCall);
    if (this.config.role === "side") {
      this.log("warn", `agy-acp: rejected agy tool ${toolCall.name ?? "(unknown)"} (call ${id}) in side call`);
      const reject = req.options?.find((o) => o.kind === "reject_once");
      if (reject) return { outcome: { outcome: "selected", optionId: reject.optionId } };
      return { outcome: { outcome: "cancelled" } };
    }
    const { response, allowed } = decidePermission({ ...req, toolCall });
    if (allowed) {
      this.turn?.park(id);
    } else {
      this.log("warn", `agy-acp: rejected agy tool ${toolCall.name ?? "(unknown)"} (call ${id})`);
    }
    return response;
  }

  readonly startTurn = Effect.fnUntraced(function* (
    this: LiveSession,
    blocks: AcpContentBlock[],
    idPrefix = "",
    report?: ReportContextLimit,
  ) {
    const sessionId = this.agySessionId;
    if (!sessionId) return yield* Effect.fail(new Error("Cannot prompt agy without an open session"));
    const turn = new LiveTurn(idPrefix);
    this.turn = turn;
    const unsubscribe = this.proc.onUpdate(sessionId, (u) => {
      if (u.sessionUpdate === "tool_call" || u.sessionUpdate === "tool_call_update") {
        const merged = mergeCall(this.toolCalls.get(u.toolCallId), u);
        this.toolCalls.set(u.toolCallId, merged);
      }
      const size = contextLimit(u);
      const modelId = this.currentModelId ?? this.config.session.modelId;
      if (size !== undefined && modelId) report?.(modelId, size);
      const violation = turn.receive(u, this.pending, this.config.role);
      if (violation) this.proc.cancel(sessionId);
    });
    // A parked prompt may settle between SDK calls, with no reader attached.
    const prompt = this.proc.prompt(sessionId, blocks).pipe(
      Effect.ensuring(Effect.sync(() => turn.finishCalls(this.pending))),
      Effect.ensuring(Effect.sync(unsubscribe)),
      Effect.onExit((exit) => Effect.sync(() => turn.settle(exit))),
    );
    const fiber = yield* Effect.forkIn(prompt, this.scope, { startImmediately: true });
    turn.done = Effect.asVoid(Fiber.await(fiber));
    return turn;
  });

  cancelTurn(): void {
    const turn = this.turn;
    if (turn && !turn.settled && this.agySessionId) this.proc.cancel(this.agySessionId);
    this.pending.rejectAll(CANCELLED_TEXT);
  }

  dispose(): Promise<void> {
    this.deferredBlocks.length = 0;
    this.turn?.detachAbort?.();
    this.pending.rejectAll(CANCELLED_TEXT);
    return Effect.runPromise(Scope.close(this.scope, Exit.void));
  }
}

export const cancelAndSettle = Effect.fnUntraced(function* (
  live: LiveSession,
  turn: LiveTurn,
  timeoutMs = CANCEL_SETTLE_TIMEOUT_MS,
) {
  turn.detachAbort?.();
  if (turn.aborted === undefined) live.cancelTurn();
  const result = yield* Effect.timeoutOption(turn.done, timeoutMs);
  if (turn.interruptWrite) yield* turn.interruptWrite;
  return Option.isSome(result);
});

export function discardSession(deps: SessionDependencies, key: string, live: LiveSession) {
  return deps.pool.get(key) === live ? deps.pool.release(key) : Effect.promise(() => live.dispose());
}
