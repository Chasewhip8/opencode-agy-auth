import { Effect, Random } from "effect";
import { StartupTimeout } from "../acp/process";
import { type CatalogModel, previousModelSystems } from "../provider/variants";
import { cancelAndSettle, discardSession, LiveSession, type SessionStart } from "../session/live";
import { fingerprintOf, renderToolIndex } from "../session/prompt";
import type { SessionRecord } from "../session/record";
import { canResumeSession, decideForkDelta, decideSync, type SyncDecision } from "../session/sync";
import type { ModelRequest, PrimaryCall } from "./request";
import { markInterrupted, runStep } from "./step";

type Continuation = Extract<SyncDecision, { kind: "continue" }>;
type Prefix = { system: string; fingerprint: string };

// Normal cached OAuth handshakes finish in about a second. Allow one fresh
// connection, not another full minute of waiting on an unavailable backend.
const RETRY_STARTUP_MS = 15_000;

function withBusySession<A, E>(live: LiveSession, work: Effect.Effect<A, E>) {
  return Effect.acquireUseRelease(
    Effect.sync(() => {
      live.busy = true;
    }),
    () => work,
    () =>
      Effect.sync(() => {
        live.busy = false;
      }),
  );
}

function hasPendingResults(live: LiveSession, decision: Continuation) {
  return decision.toolResults.some(({ toolCallId }) => live.pending.has(toolCallId));
}

// Only the process that parked a tool call can receive its result, even if the tool list has changed.
function parkedContinuation(live: LiveSession, request: ModelRequest, ctx: PrimaryCall, fingerprint: string) {
  if (!live.turn || live.dead || !ctx.tools.length || live.fingerprint === fingerprint) return;
  const { auth, session } = live.config;
  if (auth.method !== request.auth.method || auth.identity !== request.auth.identity || session.cwd !== request.cwd)
    return;
  const decision = decideSync(live.record, request.prompt, live.fingerprint);
  if (decision.kind !== "continue" || decision.abortedBlocks || !hasPendingResults(live, decision)) return;
  return decision;
}

function resolveResults(live: LiveSession, decision: Continuation, log: ModelRequest["deps"]["log"]) {
  for (const { toolCallId } of live.pending.resolveBatch(decision.toolResults)) {
    log("warn", `agy-acp: no pending agy call for tool result ${toolCallId}`);
  }
}

const acquirePrimary = Effect.fnUntraced(function* (
  request: ModelRequest,
  ctx: PrimaryCall,
  current: Prefix,
  catalog: CatalogModel | undefined,
) {
  const { deps, auth, cwd, modelId, prompt } = request;
  const { key, forkSourceKey, tools } = ctx;
  const record = yield* deps.store.get(key);
  const parent =
    !record && forkSourceKey && !deps.pool.get(forkSourceKey)?.turn ? yield* deps.store.get(forkSourceKey) : undefined;
  const saved = (record ?? parent)?.fingerprint;
  let prefix = current;
  if (catalog && saved && saved !== current.fingerprint) {
    for (const system of previousModelSystems(ctx.system, catalog)) {
      if (fingerprintOf(system, tools, auth, cwd) === saved) {
        prefix = { system, fingerprint: saved };
        break;
      }
    }
  }
  let start: SessionStart;
  if (record && canResumeSession(record, prompt, prefix.fingerprint)) {
    start = { kind: "resume", record };
  } else if (parent?.fingerprint === prefix.fingerprint && decideForkDelta(parent, prompt)) {
    start = { kind: "fork", record: parent };
  } else {
    start = { kind: "new" };
    prefix = current;
  }

  function create(startupTimeoutMs?: number) {
    const index = renderToolIndex(tools);
    function settings({ system, fingerprint }: Prefix) {
      const append = [system, index].filter(Boolean).join("\n\n");
      return { fingerprint, session: { cwd, modelId, ...(append && { systemPromptAppend: append }) } };
    }
    return LiveSession.create(
      deps,
      {
        role: "primary",
        key,
        auth,
        tools,
        ...settings(prefix),
        ...(prefix !== current && { fresh: settings(current) }),
      },
      start,
      startupTimeoutMs,
    );
  }
  // Only our local deadline before session setup is safe to retry. The failed
  // slot has closed its process and bridge; the caller owns the wait between starts.
  const acquire = (startupTimeoutMs?: number) => {
    const startup = Effect.suspend(() => create(startupTimeoutMs));
    return deps.pool.acquire(key, prefix.fingerprint, startup);
  };
  const { value: live, created } = yield* acquire().pipe(
    Effect.catchIf(
      (error) =>
        error instanceof StartupTimeout &&
        error.phase === "authenticate" &&
        (auth.method === "oauth-personal" || auth.method === "oauth-business"),
      Effect.fnUntraced(function* (error) {
        const delay = yield* Random.nextIntBetween(2_000, 5_000);
        deps.log("warn", `${error.message}; retrying startup once in ${delay}ms`);
        yield* Effect.sleep(delay);
        const { identity, method, epoch } = yield* deps.auth();
        if (identity !== auth.identity || method !== auth.method || epoch !== auth.epoch) {
          return yield* Effect.fail(new Error("agy connection changed during startup; try the active connection"));
        }
        return yield* acquire(RETRY_STARTUP_MS).pipe(
          Effect.mapError((failure) =>
            failure instanceof StartupTimeout
              ? new Error(`${failure.message} on retry. No prompt was sent; try again later.`)
              : failure,
          ),
        );
      }),
    ),
  );
  return { live, created, record };
});

function shouldCancel(live: LiveSession, decision: SyncDecision) {
  if (decision.kind !== "continue" || decision.abortedBlocks) return true;
  if (hasPendingResults(live, decision)) return false;
  return decision.blocks.length > 0 || live.turn?.hasDeferred;
}

const synchronize = Effect.fnUntraced(function* (
  request: ModelRequest,
  ctx: PrimaryCall,
  live: LiveSession,
  created: boolean,
  record: SessionRecord | undefined,
) {
  const { deps, modelId, prompt, report } = request;
  if (!created) live.bridge?.setActiveTools(new Set(ctx.tools.map((tool) => tool.name)));
  const baseline = live.initialSync === "replay" ? undefined : (record ?? live.record);
  const decision = decideSync(baseline, prompt, live.fingerprint, {
    recoverPendingTurn: live.initialSync === "recover-pending",
  });
  const reset = decision.kind === "fresh" || decision.kind === "changed";
  if (reset) live.takeDeferredBlocks();
  const previous = live.turn;
  const recovery = previous && decision.kind === "continue" ? decision.abortedBlocks : undefined;
  if (previous && shouldCancel(live, decision)) {
    const settled = yield* cancelAndSettle(live, previous, deps.cancelSettleTimeoutMs);
    if (!settled) {
      deps.log("warn", "agy-acp: cancelled agy turn did not settle in time; restarting agy");
      // The killed turn may have left partial history in agy.
      yield* markInterrupted(request, live);
      yield* discardSession(deps, ctx.key, live);
      return "restart" as const;
    }
    live.turn = undefined;
  }
  if (!created && live.initialSync !== "replay" && reset) {
    live.config.session.modelId = modelId;
    yield* live.open();
  }
  if (!live.turn) yield* live.selectModel(modelId, report);
  if (decision.kind === "continue" && !recovery) resolveResults(live, decision, deps.log);
  yield* runStep(request, live, recovery ?? decision.blocks);
  return "done" as const;
});

export const runPrimary = Effect.fn("agy.primary")(function* (
  request: ModelRequest,
  ctx: PrimaryCall,
  catalog: CatalogModel | undefined,
) {
  const { deps, auth, cwd } = request;
  const { pool } = deps;
  const { key, tools, system } = ctx;
  const current = { system, fingerprint: fingerprintOf(system, tools, auth, cwd) };
  for (;;) {
    if (pool.get(key)?.dead) yield* pool.release(key);
    const parked = pool.get(key);
    const continuation = parked && parkedContinuation(parked, request, ctx, current.fingerprint);
    if (parked && continuation) {
      yield* withBusySession(
        parked,
        Effect.gen(function* () {
          parked.bridge?.setActiveTools(new Set(tools.map((tool) => tool.name)));
          resolveResults(parked, continuation, deps.log);
          yield* runStep(request, parked, continuation.blocks);
        }),
      );
      return;
    }

    const { live, created, record } = yield* acquirePrimary(request, ctx, current, catalog);
    const outcome = yield* withBusySession(live, synchronize(request, ctx, live, created, record));
    if (outcome !== "restart") return;
  }
});
