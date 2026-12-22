import type { Plugin } from "@opencode/plugin/effect";
import { SessionID } from "@opencode/schema/session-id";
import { Effect, Option, Schema, Stream } from "effect";
import { AGY_ACP_PROVIDER_ID, CANCEL_SETTLE_TIMEOUT_MS, FORK_HEADER, KIND_HEADER, SESSION_HEADER } from "./constants";
import { flagContextToolErrors } from "./context-hook";
import type { AgyAcpDeps, LiveSession, LiveTurn } from "./live-session";
import { takeSession } from "./session-lock";

const provider = { providerID: AGY_ACP_PROVIDER_ID };
const isSessionID = Schema.is(SessionID);

export function sessionInfo(ctx: Plugin.Context, sessionID: string) {
  return isSessionID(sessionID)
    ? ctx.session.get({ sessionID }).pipe(Effect.orElseSucceed(() => undefined))
    : Effect.succeed(undefined);
}

// A tool call can leave a prompt parked between two SDK requests. Only cancel
// that exact turn, never one which has resumed or replaced it in the meantime.
const cancelParked = Effect.fnUntraced(function* (
  deps: AgyAcpDeps, id: string, live: LiveSession, turn: LiveTurn,
) {
  yield* takeSession(deps.pool, id);
  if (deps.pool.get(id) !== live || live.turn !== turn || live.busy) return;
  turn.detachAbort?.();
  live.cancelTurn();
  const settled = yield* turn.done.pipe(
    Effect.timeoutOption(deps.cancelSettleTimeoutMs ?? CANCEL_SETTLE_TIMEOUT_MS),
  );
  if (turn.interruptWrite) yield* turn.interruptWrite;
  if (deps.pool.get(id) !== live || live.turn !== turn) return;
  live.turn = undefined;
  if (live.record) {
    const { pendingTurn, deliveredCount, submittedHashes, ...rest } = live.record;
    const record = { ...rest, interrupted: true, updatedAt: Date.now() };
    live.record = record;
    yield* deps.store.set(id, record).pipe(Effect.ignore);
  }
  if (Option.isNone(settled)) yield* Effect.promise(() => deps.pool.release(id));
}, Effect.scoped);

export const registerSessionHooks = Effect.fn("agy.sessionHooks")(function* (
  ctx: Plugin.Context, deps: AgyAcpDeps, refresh: Effect.Effect<void>, shutdown: () => Promise<void>,
) {
  const scope = yield* Effect.scope;
  yield* ctx.session.hook("model.request", (ev) => Effect.gen(function* () {
    ev.headers[SESSION_HEADER] = ev.sessionID;
    ev.headers[KIND_HEADER] = ev.kind;
    if (ev.kind !== "primary") return;
    const source = (yield* sessionInfo(ctx, ev.sessionID))?.fork?.sessionID;
    if (source && source !== ev.sessionID) ev.headers[FORK_HEADER] = source;
  }), provider);

  // agy retries internally. Retrying here would submit the same turn twice.
  yield* ctx.session.hook("retry", (ev) => Effect.sync(() => {
    ev.decision = { retry: false };
  }), provider);
  yield* ctx.session.hook("context", (ev) => Effect.sync(() => {
    ev.messages = flagContextToolErrors(ev.messages);
  }), provider);

  yield* ctx.session.hook("experimental.idle", ({ sessionID: id, background }) => Effect.scoped(Effect.gen(function* () {
    const live = deps.pool.get(id);
    if (background.length || !live || live.busy || live.turn) return;
    if (!(yield* sessionInfo(ctx, id))?.parentID) return;
    yield* takeSession(deps.pool, id);
    if (deps.pool.get(id) === live && !live.busy && !live.turn) {
      yield* Effect.promise(() => deps.pool.release(id));
    }
  })));

  const events = ctx.event.subscribe({ types: [
    "session.deleted", "session.moved", "session.execution.succeeded", "session.execution.failed",
    "session.execution.interrupted", "credential.switched", "credential.updated", "location.shutdown",
  ] });
  yield* Effect.forkScoped(events.pipe(
    Stream.runForEach((ev) => Effect.gen(function* () {
      switch (ev.type) {
        case "credential.switched":
        case "credential.updated":
          if (ev.data.integrationID === AGY_ACP_PROVIDER_ID) yield* refresh;
          return;
        case "location.shutdown":
          if (!ev.location || (ev.location.directory === ctx.location.directory && ev.location.workspaceID === ctx.location.workspaceID)) {
            yield* Effect.promise(shutdown);
          }
          return;
        case "session.deleted":
        case "session.moved": {
          const id = ev.data.sessionID;
          yield* Effect.scoped(Effect.gen(function* () {
            yield* takeSession(deps.pool, id);
            yield* Effect.promise(() => deps.pool.release(id)).pipe(
              Effect.ensuring(deps.store.delete(id).pipe(Effect.ignore)),
            );
          }));
          return;
        }
        default: {
          const id = ev.data.sessionID;
          const live = deps.pool.get(id);
          if (live?.turn && !live.busy) yield* Effect.forkIn(cancelParked(deps, id, live, live.turn), scope);
        }
      }
    }).pipe(Effect.catchCause(() => Effect.logWarning(`agy: failed to handle ${ev.type}`)))),
    Effect.catch(() => Effect.logWarning("agy: host event stream failed")),
  ));
});
