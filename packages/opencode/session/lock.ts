import { Effect, Semaphore } from "effect";

type Lock = { semaphore: Semaphore.Semaphore; users: number };
const pools = new WeakMap<object, Map<string, Lock>>();

// Count waiters too: cancellation must not split a queue between two locks.
export const acquireKeyLock = Effect.fnUntraced(function* (owner: object, key: string) {
  const locks = pools.get(owner) ?? new Map<string, Lock>();
  pools.set(owner, locks);
  const lock = yield* Effect.acquireRelease(
    Effect.sync(() => {
      const lock = locks.get(key) ?? { semaphore: Semaphore.makeUnsafe(1), users: 0 };
      locks.set(key, lock);
      lock.users++;
      return lock;
    }),
    (lock) =>
      Effect.sync(() => {
        if (--lock.users === 0) locks.delete(key);
      }),
  );
  yield* lock.semaphore.takeScoped(1);
});
