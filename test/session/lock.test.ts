import { Effect, Fiber } from "effect";
import { expect, it } from "vitest";
import { acquireKeyLock } from "../../packages/opencode/session/lock";
import { lockSession } from "../fixtures/session-lock";

it("shares a queue between callback and scoped callers, even if an intermediate waiter aborts", async () => {
  const pool = {};
  const release = await lockSession(pool, "primary", undefined);
  const abort = new AbortController();
  const cancelled = lockSession(pool, "primary", abort.signal);
  const order: string[] = [];
  const waiter = Effect.runPromise(
    Effect.scoped(
      Effect.gen(function* () {
        yield* acquireKeyLock(pool, "primary");
        order.push("scoped");
        return yield* Effect.fail(new Error("caller failed"));
      }),
    ),
  );
  const last = lockSession(pool, "primary", undefined).then((release) => {
    order.push("last");
    release?.();
  });
  abort.abort();
  expect(await cancelled).toBeUndefined();
  expect(order).toEqual([]);
  release?.();
  await expect(waiter).rejects.toThrow("caller failed");
  await last;
  expect(order).toEqual(["scoped", "last"]);
});

it("interruption releases an acquired permit and pre-aborted callers never acquire", async () => {
  const pool = {};
  const owner = Effect.runFork(Effect.scoped(Effect.andThen(acquireKeyLock(pool, "primary"), Effect.never)));
  const waiter = lockSession(pool, "primary", undefined);
  await Effect.runPromise(Fiber.interrupt(owner));
  const release = await waiter;
  expect(release).toBeTypeOf("function");
  release?.();
  expect(await lockSession(pool, "primary", AbortSignal.abort())).toBeUndefined();
});
