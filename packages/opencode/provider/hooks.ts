import type { Plugin } from "@opencode/plugin/effect";
import { SessionID } from "@opencode/schema/session-id";
import { Effect, Schema, Stream } from "effect";
import { AGY_ACP_PROVIDER_ID, FORK_HEADER, KIND_HEADER, SESSION_HEADER } from "../constants";
import { cancelAndSettle, type LiveSession, type SessionDependencies } from "../session/live";
import { acquireKeyLock } from "../session/lock";
import { interruptRecord } from "../session/record";
import type { LiveTurn } from "../session/turn";
import { flagContextToolErrors } from "./context";

const provider = { providerID: AGY_ACP_PROVIDER_ID };
const isSessionID = Schema.is(SessionID);

export function sessionInfo(ctx: Plugin.Context, sessionID: string) {
  return isSessionID(sessionID)
    ? ctx.session.get({ sessionID }).pipe(Effect.orElseSucceed(() => undefined))
    : Effect.succeed(undefined);
}

function releaseProcess(pool: SessionDependencies["pool"], id: string) {
  return pool.release(id).pipe(Effect.catch(() => Effect.logWarning("agy: failed to release session process")));
}

const cancelParked = Effect.fnUntraced(function* (
  deps: SessionDependencies,
  id: string,
  live: LiveSession,
  turn: LiveTurn,
) {
  yield* acquireKeyLock(deps.pool, id);
  if (deps.pool.get(id) !== live || live.turn !== turn || live.busy) return;
  const settled = yield* cancelAndSettle(live, turn, deps.cancelSettleTimeoutMs);
  if (deps.pool.get(id) !== live || live.turn !== turn) return;
  live.turn = undefined;
  if (live.record) {
    const record = interruptRecord(live.record.agySessionId, live.record.fingerprint, live.record);
    live.record = record;
    yield* deps.store.set(id, record).pipe(Effect.ignore);
  }
  if (!settled) yield* releaseProcess(deps.pool, id);
}, Effect.scoped);

const forgetSession = Effect.fnUntraced(function* ({ pool, store }: SessionDependencies, id: string) {
  yield* acquireKeyLock(pool, id);
  yield* releaseProcess(pool, id).pipe(Effect.ensuring(store.delete(id).pipe(Effect.ignore)));
}, Effect.scoped);

const releaseIdleChild = Effect.fnUntraced(function* (ctx: Plugin.Context, { pool }: SessionDependencies, id: string) {
  const live = pool.get(id);
  if (!live || live.busy || live.turn) return;
  if (!(yield* sessionInfo(ctx, id))?.parentID) return;
  yield* acquireKeyLock(pool, id);
  if (pool.get(id) === live && !live.busy && !live.turn) {
    yield* releaseProcess(pool, id);
  }
}, Effect.scoped);

export const registerSessionHooks = Effect.fn("agy.sessionHooks")(function* (
  ctx: Plugin.Context,
  deps: SessionDependencies,
  refresh: Effect.Effect<void>,
  shutdown: () => Promise<void>,
) {
  const scope = yield* Effect.scope;
  yield* ctx.session.hook(
    "model.request",
    (ev) =>
      Effect.gen(function* () {
        ev.headers[SESSION_HEADER] = ev.sessionID;
        ev.headers[KIND_HEADER] = ev.kind;
        if (ev.kind !== "primary") return;
        const source = (yield* sessionInfo(ctx, ev.sessionID))?.fork?.sessionID;
        if (source && source !== ev.sessionID) ev.headers[FORK_HEADER] = source;
      }),
    provider,
  );

  // agy retries internally. Retrying here would submit the same turn twice.
  yield* ctx.session.hook(
    "retry",
    (ev) =>
      Effect.sync(() => {
        ev.decision = { retry: false };
      }),
    provider,
  );
  yield* ctx.session.hook(
    "context",
    (ev) =>
      Effect.sync(() => {
        ev.messages = flagContextToolErrors(ev.messages);
      }),
    provider,
  );

  yield* ctx.session.hook("experimental.idle", ({ sessionID, background }) =>
    background.length ? Effect.void : releaseIdleChild(ctx, deps, sessionID),
  );

  const events = ctx.event.subscribe({
    types: [
      "session.deleted",
      "session.moved",
      "session.execution.succeeded",
      "session.execution.failed",
      "session.execution.interrupted",
      "credential.switched",
      "credential.updated",
      "location.shutdown",
    ],
  });
  const handle = Effect.fnUntraced(function* (event: Stream.Success<typeof events>) {
    switch (event.type) {
      case "credential.switched":
      case "credential.updated":
        if (event.data.integrationID === AGY_ACP_PROVIDER_ID) yield* refresh;
        return;
      case "location.shutdown": {
        const { location } = event;
        if (
          location &&
          (location.directory !== ctx.location.directory || location.workspaceID !== ctx.location.workspaceID)
        )
          return;
        yield* Effect.promise(shutdown);
        return;
      }
      case "session.deleted":
      case "session.moved":
        return yield* forgetSession(deps, event.data.sessionID);
      case "session.execution.succeeded":
      case "session.execution.failed":
      case "session.execution.interrupted": {
        const id = event.data.sessionID;
        const live = deps.pool.get(id);
        if (live?.turn && !live.busy) yield* Effect.forkIn(cancelParked(deps, id, live, live.turn), scope);
      }
    }
  });
  yield* events.pipe(
    Stream.runForEach((event) =>
      handle(event).pipe(Effect.catchCause(() => Effect.logWarning(`agy: failed to handle ${event.type}`))),
    ),
    Effect.catch(() => Effect.logWarning("agy: host event stream failed")),
    Effect.forkScoped,
  );
});
