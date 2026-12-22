import { Cause, Effect, Exit, Scope } from "effect";
import { acquireKeyLock } from "../../packages/opencode/session/lock";

export async function lockSession(owner: object, key: string, signal?: AbortSignal) {
  if (signal?.aborted) return undefined;
  const scope = Scope.makeUnsafe();
  const exit = await Effect.runPromiseExit(Scope.provide(acquireKeyLock(owner, key), scope), { signal });
  const release = () => Effect.runSync(Scope.close(scope, exit));
  if (Exit.isSuccess(exit)) return release;
  release();
  if (!Cause.hasInterruptsOnly(exit.cause)) throw Cause.squash(exit.cause);
  return undefined;
}
