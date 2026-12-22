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
import { StreamMapper, mapUsage } from "./stream-map";

export interface AgyAuth {
  method: AgyAuthMethod;
  apiKey?: string;
  /** Non-secret: used in persisted session fingerprints and auth tags. */
  identity: string;
  epoch?: number;
}

export interface AgyAcpDeps {
  pool: AgyProcessPool<LiveSession>;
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

export type TurnEvent =
  | { kind: "part"; part: LanguageModelV3StreamPart; bridgeCallId?: string }
  | { kind: "violation"; toolName: string };

/** A warm process can outlive the account that started it. */
export type ReportContextLimit = (modelId: string, size: number) => void;

const USAGE_FIELDS = [
  "inputTokens",
  "cachedReadTokens",
  "cachedWriteTokens",
  "outputTokens",
  "thoughtTokens",
] as const;

type UsageField = (typeof USAGE_FIELDS)[number];

/** One agy prompt can span several SDK calls while waiting for tool results. */
export class LiveTurn {
  readonly queue: TurnEvent[] = [];
  readonly mapper: StreamMapper;
  readonly parked = new Set<string>();
  /** agy can abandon advertised calls before permission or MCP claim. */
  readonly pendingBridgeParts = new Map<string, LanguageModelV3StreamPart>();
  readonly signal = Latch.makeUnsafe();
  settled?: Exit.Exit<PromptResult, Error>;
  aborted?: unknown;
  done: Effect.Effect<void> = Effect.void;
  detachAbort: (() => void) | undefined;
  interruptWrite?: Effect.Effect<void>;
  answered = false;
  /** Uncommitted steering must be sent again if the reader detaches. */
  hasDeferred = false;
  inputHashes?: string[];
  contextUsed?: number;
  pendingStepUsed: number | undefined;
  pendingStepTurnUsage: AcpUsage | undefined;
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

export type SessionStart =
  | { kind: "new" }
  | { kind: "resume" | "fork"; record: SessionRecord };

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

  static create(deps: AgyAcpDeps, config: LiveSessionConfig, start: SessionStart): Promise<LiveSession> {
    // The process and bridge belong to the pool, not the requesting stream.
    const scope = Scope.makeUnsafe();
    return Effect.runPromise(LiveSession.start(deps, config, start, scope).pipe(
      Scope.provide(scope),
      Effect.onError((cause) => Scope.close(scope, Exit.failCause(cause))),
    ));
  }

  private static readonly start = Effect.fnUntraced(function* (
    deps: AgyAcpDeps, config: LiveSessionConfig, start: SessionStart, scope: Scope.Closeable,
  ) {
    const binaryPath = yield* deps.ensurePlugin().pipe(Effect.mapError((error) =>
      error instanceof AgyAcpError ? error : new AgyAcpError("plugin_install", `agy plugin install failed: ${error.message}`),
    ));
    let live: LiveSession | undefined;
    const pending = new PendingTools({
      softTimeoutMs: deps.softTimeoutMs ?? MCP_SOFT_TIMEOUT_MS,
      onClaim: (id) => live?.parkBridgeCall(id),
    });
    const bridge = config.role === "side"
      ? undefined
      : yield* McpBridge.acquire({
          tools: config.tools,
          pending,
          log: (m) => deps.log("warn", m),
        });
    return yield* Effect.gen(function* () {
      const proc = yield* Effect.acquireRelease(AgyAcpProcess.start({
        binaryPath,
        ...(config.role === "side" ? { args: AGY_SIDE_SPAWN_ARGS } : {}),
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
      const models = yield* live.startSession(start);
      deps.onAuthStatus?.(undefined, config.auth);
      deps.onModels?.(models, config.auth);
      if (config.role === "primary" && config.tools.length > 0 && bridge) {
        const connected = yield* bridge.awaitClient(deps.bridgeConnectTimeoutMs ?? BRIDGE_CONNECT_TIMEOUT_MS);
        if (!connected) return yield* Effect.fail(new AgyAcpError("bridge_unreachable", BRIDGE_NOT_CONNECTED_TEXT));
      }
      return live;
    }).pipe(Effect.tapError((error) => Effect.sync(() => {
      const classified = classifyAgyError(error instanceof SessionSelectionError ? error.cause : error);
      if (classified.code === "auth_required") deps.onAuthStatus?.(classified.message, config.auth);
    })));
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
    this.callOrder.length = 0;
    this.deferredBlocks.length = 0;
    this.pending.rejectAll(CANCELLED_TEXT);
    this.pending.takeLateResults();
    const prev = this.agySessionId;
    this.agySessionId = undefined;
    this.currentModelId = undefined;
    this.record = undefined;
    this.initialSync = undefined;
    this.lastContextUsed = 0;
    this.lastContextAt = 0;
    if (prev) yield* this.proc.closeSession(prev);
  });

  recordContextUsed(used: number | undefined): void {
    if (typeof used !== "number" || !Number.isFinite(used) || used <= 0) return;
    this.lastContextUsed = used;
    this.lastContextAt = this.now();
  }

  /** agy before 1.5.30 reports context use but no cumulative turnUsage. */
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

  /** PromptResult.usage includes rounds already counted at tool pauses. */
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

  private readonly restore = Effect.fnUntraced(function* (this: LiveSession, mode: "resume" | "fork", sessionId: string) {
    if (mode === "fork") {
      if (!this.proc.supportsFork) return undefined;
      yield* this.close();
    }
    const restore = mode === "resume"
      ? this.proc.resumeSession(sessionId, this.config.session)
      : this.proc.forkSession(sessionId, this.config.session);
    return yield* restore.pipe(Effect.catchIf(
      (error) => !this.dead && !this.proc.connectionClosed && missingSession(error),
      (error) => Effect.sync(() => {
        this.log("warn", `agy session/${mode} failed, opening a new session: ${error.message}`);
        return undefined;
      }),
    ));
  });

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
    if (this.config.role === "side") {
      this.log("warn", `agy-acp: rejected agy tool ${toolCall.name ?? "(unknown)"} (call ${id}) in side call`);
      const reject = req.options?.find((o) => o.kind === "reject_once");
      if (reject) return { outcome: { outcome: "selected", optionId: reject.optionId } };
      return { outcome: { outcome: "cancelled" } };
    }
    const { response, allowed } = decidePermission({ ...req, toolCall });
    if (allowed) {
      this.parkBridgeCall(id);
    } else {
      this.log("warn", `agy-acp: rejected agy tool ${toolCall.name ?? "(unknown)"} (call ${id})`);
    }
    return response;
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
      if (ev.bridgeCall && (this.config.role === "side" || terminalOnArrival)) {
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
    // A parked prompt may settle between SDK calls, with no reader attached.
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
