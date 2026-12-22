import { Cause, Effect, Exit, Scope } from "effect";
import { takeSession } from "../../src/acp/session-lock";

/** Hold a session across the test's own promise boundaries until released. */
export async function lockSession(owner: object, key: string, signal?: AbortSignal) {
  if (signal?.aborted) return undefined;
  const scope = Scope.makeUnsafe();
  const exit = await Effect.runPromiseExit(Scope.provide(takeSession(owner, key), scope), { signal });
  const release = () => Effect.runSync(Scope.close(scope, exit));
  if (Exit.isSuccess(exit)) return release;
  release();
  if (!Cause.hasInterruptsOnly(exit.cause)) throw Cause.squash(exit.cause);
  return undefined;
}
