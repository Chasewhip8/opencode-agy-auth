import type { LanguageModelV3StreamPart, LanguageModelV3Usage } from "@ai-sdk/provider";
import { Effect, Exit, Fiber, Latch, Scope } from "effect";
import {
  AGY_SIDE_SPAWN_ARGS,
  BRIDGE_CONNECT_TIMEOUT_MS,
  CANCELLED_TEXT,
  MCP_SOFT_TIMEOUT_MS,
  PROMPT_CACHE_TTL_MS,
} from "./constants";
import { AgyAcpError, BRIDGE_NOT_CONNECTED_TEXT, classifyAgyError } from "./errors";
import { McpBridge, PendingTools, type BridgeToolDef } from "./mcp-bridge";
import { decidePermission } from "./permission";
import {
  AgyAcpProcess,
  SessionSelectionError,
  buildAgyEnv,
  type AcpContentBlock,
  type AcpModelInfo,
  type AcpPermissionRequest,
  type AcpPermissionResponse,
  type AcpSessionUpdate,
  type AcpToolCall,
  type AcpUsage,
  type AgyAuthMethod,
  type AgyProcessPool,
  type NewSessionParams,
  type PoolEntry,
  type PromptResult,
} from "./process";
import { JsonRpcError } from "./rpc";
import type { SessionRecord, SessionStoreLike } from "./session-sync";
import { StreamMapper, classifyToolCall, mapUsage } from "./stream-map";

/** One resolved credential for a call. `identity` is non-secret (never the raw key). */
export interface AgyAuth {
  method: AgyAuthMethod;
  apiKey?: string;
  identity: string;
  epoch?: number;
}

export interface AgyAcpDeps {
  pool: AgyProcessPool<LiveSession>;
  store: SessionStoreLike;
  cwd: string;
  /** Resolves the working directory for a specific OpenCode session; falls back to `cwd`. */
  resolveCwd?: (sessionID: string) => Effect.Effect<string | undefined, Error>;
  env: NodeJS.ProcessEnv;
  /** Resolves the active credential once per call. */
  auth: () => Effect.Effect<AgyAuth, Error>;
  /** Install the bridge on first use and return the exact CLI that was checked. */
  ensurePlugin: () => Effect.Effect<string, Error>;
  onModels?: (models: AcpModelInfo[], auth: AgyAuth) => void;
  /** Reports the context window size agy advertised in `usage_update.size` for a model. */
  onContextLimit?: (modelId: string, size: number, auth: AgyAuth) => void;
  /**
   * Reports the auth outcome of starting agy: `undefined` after a successful
   * `authenticate` + `session/new`, else the auth-required message.
   */
  onAuthStatus?: (failure: string | undefined, auth: AgyAuth) => void;
  log: (level: "info" | "warn" | "error", msg: string) => void;
  bridgeConnectTimeoutMs?: number;
  softTimeoutMs?: number;
  cancelSettleTimeoutMs?: number;
  /** agy idle-kill delay (tests); defaults to IDLE_TIMEOUT_MS. */
  idleTimeoutMs?: number;
  /** agy RPC control timeout (tests); defaults to RPC_CONTROL_TIMEOUT_MS. */
  controlTimeoutMs?: number;
  /** Clock function (tests); defaults to Date.now. */
  now?: () => number;
}

export type TurnEvent =
  | { kind: "part"; part: LanguageModelV3StreamPart; bridgeCallId?: string }
  | { kind: "violation"; toolName: string };

/** Bound by the initiating SDK call, not by the lifetime of the pooled process. */
export type ReportContextLimit = (modelId: string, size: number) => void;

const USAGE_FIELDS = [
  "inputTokens",
  "cachedReadTokens",
  "cachedWriteTokens",
  "outputTokens",
  "thoughtTokens",
] as const;

type UsageField = (typeof USAGE_FIELDS)[number];

/** One agy `session/prompt`; it can outlive a single doStream (open across tool calls). */
export class LiveTurn {
  readonly queue: TurnEvent[] = [];
  readonly mapper: StreamMapper;
  readonly parked = new Set<string>();
  /** Bridge `tool-call` parts held until agy parks them via permission or MCP claim. */
  readonly pendingBridgeParts = new Map<string, LanguageModelV3StreamPart>();
  readonly signal = Latch.makeUnsafe();
  settled?: Exit.Exit<PromptResult, Error>;
  aborted?: unknown;
  done: Effect.Effect<void> = Effect.void;
  detachAbort: (() => void) | undefined;
  interruptWrite?: Effect.Effect<void>;
  /** True once agy streamed answer text or a tool call (thinking alone does not count). */
  answered = false;
  /** True while this turn carries previously deferred steering blocks not yet committed by a tool-calls pause. */
  hasDeferred = false;
  /** Non-system message hashes already submitted to agy for this turn (persisted if interrupted). */
  inputHashes?: string[];
  /** Latest context use agy reported through `usage_update` (tokens). */
  contextUsed?: number;
  /** Unemitted positive `usage_update.used` awaiting the next `tool-calls` step. */
  pendingStepUsed: number | undefined;
  /** Unemitted cumulative `usage_update._meta.antigravity.turnUsage` awaiting the next `tool-calls` step. */
  pendingStepTurnUsage: AcpUsage | undefined;
  /** Cumulative token counts already emitted across `tool-calls` steps in this turn. */
  readonly emittedUsage: Record<UsageField, number> = {
    inputTokens: 0,
    cachedReadTokens: 0,
    cachedWriteTokens: 0,
    outputTokens: 0,
    thoughtTokens: 0,
  };

  constructor(idPrefix = "") {
    this.mapper = new StreamMapper(idPrefix);
  }

  setAbortSignal(signal: AbortSignal | undefined, onAbort: (reason: unknown) => void): void {
    this.detachAbort?.();
    this.detachAbort = undefined;
    if (!signal) return;
    const listener = () => onAbort(signal.reason);
    if (signal.aborted) return listener();
    signal.addEventListener("abort", listener, { once: true });
    this.detachAbort = () => signal.removeEventListener("abort", listener);
  }
}

export interface LiveSessionConfig {
  key: string | undefined;
  fingerprint: string;
  tools: BridgeToolDef[];
  /** Side call: runs the tool-free opencode-side agent without an MCP bridge and rejects all permissions. */
  sideCall?: boolean;
  session: NewSessionParams;
  auth: AgyAuth;
  /** agy session id stored for this OpenCode session; resumed instead of opening a new one when set. */
  resumeId?: string;
  /** agy session id of a parent session to fork via `session/fork` when supported. */
  forkFromId?: string;
  /** When restoring a pre-variant conversation, only the old session should use its old identity. */
  fresh?: { fingerprint: string; session: NewSessionParams };
}

function mergeCall(previous: AcpToolCall | undefined, update: AcpToolCall): AcpToolCall {
  const defined = Object.fromEntries(Object.entries(update).filter(([, value]) => value !== undefined));
  return { ...previous, ...defined, toolCallId: update.toolCallId };
}

function missingSession(error: Error): boolean {
  // Never replay a session agy already attached to, even if a subsequent
  // model/mode selection failed with a similar-looking RPC error.
  if (error instanceof SessionSelectionError || !(error instanceof JsonRpcError)) return false;
  return error.code === -32601 || error.code === -32002 ||
    /\b(?:unknown|missing|expired|deleted) session\b|\bsession\b.*\b(?:not found|does not exist|expired|unsupported|not supported)\b/i.test(error.message);
}

function validContextLimit(u: AcpSessionUpdate): number | undefined {
  return u.sessionUpdate === "usage_update" && typeof u.size === "number" && Number.isFinite(u.size) && u.size > 0
    ? u.size
    : undefined;
}

function validTurnUsage(u: AcpSessionUpdate): AcpUsage | undefined {
  if (u.sessionUpdate !== "usage_update") return undefined;
  const raw = u._meta?.antigravity?.turnUsage;
  if (!raw || typeof raw !== "object") return undefined;
  const out: AcpUsage = {};
  let hasPositive = false;
  for (const key of USAGE_FIELDS) {
    const v = raw[key];
    if (typeof v === "number" && Number.isFinite(v) && v >= 0) {
      out[key] = v;
      if (v > 0) hasPositive = true;
    }
  }
  return hasPositive ? out : undefined;
}

/** agy process + MCP bridge + agy session for one OpenCode session. */
export class LiveSession implements PoolEntry {
  agySessionId: string | undefined;
  currentModelId: string | undefined;
  turn: LiveTurn | undefined;
  /** True only while `runLocked` holds the session lock and drives a step. */
  busy = false;
  dead = false;
  record: SessionRecord | undefined;
  /** True while the current agy session was resumed from the store (it already holds the history). */
  resumed = false;
  /** True while the current agy session was created via `session/fork` (it already holds the parent's history). */
  forked = false;
  /** True after resuming a `pendingTurn` record across a restart until the first recovery sync writes a record. */
  needsPendingTurnRecovery = false;
  /** True when a newly opened session (not resumed/forked) still needs a full fresh replay despite an older stored record. */
  needsFreshSync = false;
  turnSeq = 0;
  readonly callOrder: string[] = [];
  private deferredBlocks: AcpContentBlock[] = [];
  private readonly toolCalls = new Map<string, AcpToolCall>();
  private readonly deadListeners: Array<() => void> = [];
  private lastContextUsed = 0;
  private lastContextAt = 0;

  get fingerprint(): string {
    return this.config.fingerprint;
  }

  private constructor(
    private readonly scope: Scope.Closeable,
    readonly proc: AgyAcpProcess,
    readonly bridge: McpBridge | undefined,
    readonly pending: PendingTools,
    readonly config: LiveSessionConfig,
    private readonly log: AgyAcpDeps["log"],
    private readonly now: () => number = Date.now,
  ) {
    // Any exit (idle kill, crash, dispose) frees the bridge and fails pending calls.
    void proc.exited.then(() => {
      this.dead = true;
      this.pending.rejectAll(CANCELLED_TEXT);
      this.turn?.detachAbort?.();
      // The connection rejects pending RPCs on exit. Let the prompt publish
      // the actual crash (including stderr) before interrupting child fibers.
      Effect.runFork(Effect.andThen(this.turn?.done ?? Effect.void, Scope.close(scope, Exit.void)));
      for (const listener of this.deadListeners.splice(0)) listener();
    });
    proc.onPermissionRequest((req) => this.onPermission(req));
  }

  static create(deps: AgyAcpDeps, config: LiveSessionConfig): Promise<LiveSession> {
    // The pool, not the requesting stream, owns both resources. Transfer this
    // scope to LiveSession only after startup and the bridge handshake succeed.
    const scope = Scope.makeUnsafe();
    return Effect.runPromise(LiveSession.start(deps, config, scope).pipe(
      Scope.provide(scope),
      Effect.onError((cause) => Scope.close(scope, Exit.failCause(cause))),
    ));
  }

  private static readonly start = Effect.fnUntraced(function* (deps: AgyAcpDeps, config: LiveSessionConfig, scope: Scope.Closeable) {
    const binaryPath = yield* deps.ensurePlugin().pipe(Effect.mapError((error) =>
      error instanceof AgyAcpError ? error : new AgyAcpError("plugin_install", `agy plugin install failed: ${error.message}`),
    ));
    let live: LiveSession | undefined;
    const pending = new PendingTools({
      softTimeoutMs: deps.softTimeoutMs ?? MCP_SOFT_TIMEOUT_MS,
      onClaim: (id) => live?.markClaimed(id),
    });
    const bridge = config.sideCall
      ? undefined
      : yield* McpBridge.acquire({
          tools: config.tools,
          pending,
          log: (m) => deps.log("warn", m),
        });
    return yield* Effect.gen(function* () {
      const proc = yield* Effect.acquireRelease(AgyAcpProcess.start({
        binaryPath,
        ...(config.sideCall ? { args: AGY_SIDE_SPAWN_ARGS } : {}),
        cwd: config.session.cwd,
        env: buildAgyEnv(deps.env, {
          ...(bridge ? { bridgeUrl: bridge.url, bridgeToken: bridge.token } : {}),
          authMethod: config.auth.method,
          ...(config.auth.apiKey !== undefined ? { apiKey: config.auth.apiKey } : {}),
        }),
        authMethod: config.auth.method,
        ...(deps.idleTimeoutMs === undefined ? {} : { idleTimeoutMs: deps.idleTimeoutMs }),
        ...(deps.controlTimeoutMs === undefined ? {} : { controlTimeoutMs: deps.controlTimeoutMs }),
      }), (proc) => Effect.promise(() => proc.dispose()));
      live = new LiveSession(scope, proc, bridge, pending, config, deps.log, deps.now);
      const models = config.resumeId
        ? yield* live.restore("resume", config.resumeId)
        : config.forkFromId
          ? yield* live.restore("fork", config.forkFromId)
          : yield* live.open();
      deps.onAuthStatus?.(undefined, config.auth);
      deps.onModels?.(models, config.auth);
      if (config.tools.length > 0 && bridge) {
        const connected = yield* bridge.awaitClient(deps.bridgeConnectTimeoutMs ?? BRIDGE_CONNECT_TIMEOUT_MS);
        if (!connected) return yield* Effect.fail(new AgyAcpError("bridge_unreachable", BRIDGE_NOT_CONNECTED_TEXT));
      }
      return live;
    }).pipe(Effect.tapError((error) => Effect.sync(() => {
      const classified = classifyAgyError(error instanceof SessionSelectionError ? error.cause : error);
      if (classified.code === "auth_required") deps.onAuthStatus?.(classified.message, config.auth);
    })));
  });

  /** Runs `listener` once the agy process has exited (immediately if it already has). */
  onDead(listener: () => void): void {
    if (this.dead) listener();
    else this.deadListeners.push(listener);
  }

  /** Queues steering blocks to send once the active turn finishes. */
  deferBlocks(blocks: AcpContentBlock[]): void {
    if (blocks.length > 0) this.deferredBlocks.push(...blocks);
  }

  /** Returns and clears any deferred steering blocks. */
  takeDeferredBlocks(): AcpContentBlock[] {
    return this.deferredBlocks.splice(0);
  }

  /** Closes the current agy session (if any) and clears per-session state, keeping the agy process warm. */
  readonly close = Effect.fnUntraced(function* (this: LiveSession) {
    this.toolCalls.clear();
    this.callOrder.length = 0;
    this.deferredBlocks.length = 0;
    this.pending.rejectAll(CANCELLED_TEXT);
    this.pending.takeLateResults();
    const prev = this.agySessionId;
    this.agySessionId = undefined;
    this.currentModelId = undefined;
    this.record = undefined;
    this.resumed = false;
    this.forked = false;
    this.lastContextUsed = 0;
    this.lastContextAt = 0;
    if (prev) yield* this.proc.closeSession(prev);
  });

  /** Records the latest positive context size so the next step/turn knows the cacheable prefix. */
  recordContextUsed(used: number | undefined): void {
    if (typeof used !== "number" || !Number.isFinite(used) || used <= 0) return;
    this.lastContextUsed = used;
    this.lastContextAt = this.now();
  }

  /**
   * Consumes the unemitted `usage_update` for a `tool-calls` pause.
   * Prefers exact cumulative `_meta.antigravity.turnUsage` deltas (agy >= 1.5.30) and falls back
   * to the `usage_update.used` heuristic on older agy versions. Subsequent calls in the same
   * parallel batch (no new `usage_update`) emit empty usage.
   */
  takeStepUsage(turn: LiveTurn): LanguageModelV3Usage {
    const turnUsage = turn.pendingStepTurnUsage;
    if (turnUsage) {
      turn.pendingStepTurnUsage = undefined;
      turn.pendingStepUsed = undefined;
      this.recordContextUsed(turn.contextUsed);
      const delta: AcpUsage = {};
      for (const key of USAGE_FIELDS) {
        const value = turnUsage[key];
        if (value === undefined) continue;
        const step = Math.max(0, value - turn.emittedUsage[key]);
        turn.emittedUsage[key] += step;
        delta[key] = step;
      }
      return mapUsage(delta);
    }
    const used = turn.pendingStepUsed;
    if (used === undefined) return mapUsage(undefined);
    turn.pendingStepUsed = undefined;
    const now = this.now();
    const prevUsed =
      this.lastContextUsed > 0 && now - this.lastContextAt <= PROMPT_CACHE_TTL_MS ? this.lastContextUsed : 0;
    const cacheRead = Math.min(prevUsed, used);
    const inputTokens = used - cacheRead;
    turn.emittedUsage.inputTokens += inputTokens;
    turn.emittedUsage.cachedReadTokens += cacheRead;
    this.lastContextUsed = used;
    this.lastContextAt = now;
    return mapUsage({
      inputTokens,
      ...(cacheRead > 0 ? { cachedReadTokens: cacheRead } : {}),
    });
  }

  /**
   * Reconciles `PromptResult.usage` (cumulative across all internal LLM rounds in the turn)
   * against tokens already attributed on intermediate `tool-calls` steps.
   */
  reconcileTurnUsage(turn: LiveTurn, usage?: AcpUsage): LanguageModelV3Usage {
    this.recordContextUsed(turn.contextUsed);
    if (!usage) return mapUsage(undefined);
    const residual: AcpUsage = { ...usage };
    for (const key of USAGE_FIELDS) {
      const value = usage[key];
      if (value !== undefined) residual[key] = Math.max(0, value - turn.emittedUsage[key]);
    }
    return mapUsage(residual);
  }

  /** Opens a new agy session (closing the current one, if any). */
  readonly open = Effect.fnUntraced(function* (this: LiveSession) {
    yield* this.close();
    if (this.config.fresh) {
      this.config.session = this.config.fresh.session;
      this.config.fingerprint = this.config.fresh.fingerprint;
      delete this.config.fresh;
    }
    this.needsPendingTurnRecovery = false;
    this.needsFreshSync = false;
    const res = yield* this.proc.newSession(this.config.session);
    this.agySessionId = res.sessionId;
    this.currentModelId = res.currentModelId ?? this.config.session.modelId;
    return res.models;
  });

  /**
   * Reattach or fork a persisted session with its cached history. Only a missing
   * session or unsupported method can safely fall back to opening a fresh one.
   */
  readonly restore = Effect.fnUntraced(function* (this: LiveSession, mode: "resume" | "fork", sessionId: string) {
    if (mode === "fork") {
      if (!this.proc.supportsFork) return yield* this.open();
      yield* this.close();
    }
    const restore = mode === "resume"
      ? this.proc.resumeSession(sessionId, this.config.session)
      : this.proc.forkSession(sessionId, this.config.session);
    const res = yield* restore.pipe(Effect.catchIf(
      (error) => !this.dead && !this.proc.connectionClosed && missingSession(error),
      (error) => Effect.sync(() => {
        this.log("warn", `agy session/${mode} failed, opening a new session: ${error.message}`);
        return undefined;
      }),
    ));
    if (!res) return yield* this.open();
    this.agySessionId = res.sessionId;
    this.currentModelId = res.currentModelId ?? this.config.session.modelId;
    this.resumed = mode === "resume";
    this.forked = mode === "fork";
    return res.models;
  });

  /** Switches the active model on the live agy session in place when needed. */
  readonly selectModel = Effect.fnUntraced(function* (this: LiveSession, modelId: string, report?: ReportContextLimit) {
    const sessionId = this.agySessionId;
    if (!sessionId || this.currentModelId === modelId) {
      this.config.session.modelId = modelId;
      return;
    }
    let observedSize: number | undefined;
    const unsubscribe = this.proc.onUpdate(sessionId, (u) => {
      const size = validContextLimit(u);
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
    if (this.config.sideCall) {
      this.log("warn", `agy-acp: rejected agy tool ${toolCall.name ?? "(unknown)"} (call ${id}) in side call`);
      const reject = req.options?.find((o) => o.kind === "reject_once");
      if (reject) return { outcome: { outcome: "selected", optionId: reject.optionId } };
      return { outcome: { outcome: "cancelled" } };
    }
    const { response, allowed } = decidePermission({ ...req, toolCall });
    if (allowed && classifyToolCall(toolCall).kind === "bridge") {
      // Bridge calls wait on OpenCode; nothing else is allowed.
      this.parkBridgeCall(id);
    } else if (!allowed) {
      this.log("warn", `agy-acp: rejected agy tool ${toolCall.name ?? "(unknown)"} (call ${id})`);
    }
    return response;
  }

  private markClaimed(id: string): void {
    this.parkBridgeCall(id);
  }

  private parkBridgeCall(id: string): void {
    const turn = this.turn;
    if (!turn) return;
    turn.parked.add(id);
    this.flushParkedBridgeCalls(turn);
    turn.signal.openUnsafe();
  }

  private flushParkedBridgeCalls(turn: LiveTurn): void {
    for (const [id, part] of turn.pendingBridgeParts) {
      if (!turn.parked.has(id)) break;
      turn.pendingBridgeParts.delete(id);
      turn.queue.push({ kind: "part", part, bridgeCallId: id });
    }
  }

  private dropUnparkedBridgeCall(turn: LiveTurn, id: string): void {
    if (turn.parked.has(id) || !turn.pendingBridgeParts.delete(id)) return;
    this.pending.drop(id);
    const i = this.callOrder.indexOf(id);
    if (i >= 0) this.callOrder.splice(i, 1);
    this.flushParkedBridgeCalls(turn);
  }

  readonly startTurn = Effect.fnUntraced(function* (
    this: LiveSession, blocks: AcpContentBlock[], idPrefix = "", report?: ReportContextLimit,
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
      if (
        u.sessionUpdate === "tool_call_update" &&
        (u.status === "failed" || u.status === "completed") &&
        turn.pendingBridgeParts.has(u.toolCallId)
      ) {
        this.dropUnparkedBridgeCall(turn, u.toolCallId);
      }
      if (u.sessionUpdate === "usage_update" && typeof u.used === "number" && Number.isFinite(u.used)) {
        turn.contextUsed = u.used;
        if (u.used > 0) turn.pendingStepUsed = u.used;
      }
      const turnUsage = validTurnUsage(u);
      if (turnUsage) turn.pendingStepTurnUsage = turnUsage;
      const contextSize = validContextLimit(u);
      if (contextSize !== undefined) {
        const modelId = this.currentModelId ?? this.config.session.modelId;
        if (modelId) report?.(modelId, contextSize);
      }
      const ev = turn.mapper.map(u);
      const terminalOnArrival =
        u.sessionUpdate === "tool_call" && (u.status === "failed" || u.status === "completed");
      if (ev.bridgeCall && (this.config.sideCall || terminalOnArrival)) {
        // Side calls have no bridge, and already-terminal tool_call updates will never park.
        const { callId } = ev.bridgeCall;
        ev.parts = ev.parts.filter((p) => !(p.type === "tool-call" && p.toolCallId === callId));
        delete ev.bridgeCall;
      }
      if (ev.bridgeCall) {
        this.pending.expect(ev.bridgeCall);
        this.callOrder.push(ev.bridgeCall.callId);
      }
      for (const part of ev.parts) {
        const isBridge = part.type === "tool-call" && part.toolCallId === ev.bridgeCall?.callId;
        if (isBridge) {
          turn.pendingBridgeParts.set(part.toolCallId, part);
          this.flushParkedBridgeCalls(turn);
        } else {
          turn.queue.push({ kind: "part", part });
        }
      }
      if (ev.violation) {
        turn.queue.push({ kind: "violation", toolName: ev.violation.toolName });
        this.proc.cancel(sessionId);
      }
      turn.signal.openUnsafe();
    });
    const cleanupOnSettle = () => {
      for (const id of [...turn.pendingBridgeParts.keys()]) {
        this.dropUnparkedBridgeCall(turn, id);
      }
      for (const id of turn.parked) {
        this.pending.abandonById(id);
      }
    };
    // A prompt outlives the SDK stream when parked on MCP. Its own finalizer
    // publishes the result and wakes the next reader, even on a process crash.
    const prompt = this.proc.prompt(sessionId, blocks).pipe(
      Effect.ensuring(Effect.sync(cleanupOnSettle)),
      Effect.ensuring(Effect.sync(unsubscribe)),
      Effect.onExit((exit) => Effect.sync(() => {
        turn.settled = exit;
        turn.detachAbort?.();
        turn.signal.openUnsafe();
      })),
    );
    const fiber = yield* Effect.forkIn(prompt, this.scope, { startImmediately: true });
    turn.done = Effect.asVoid(Fiber.await(fiber));
    return turn;
  });

  /** Cancels the open turn (if any) and fails every pending bridge call. */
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
