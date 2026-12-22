import { Deferred, Effect, Exit, Fiber } from "effect";
import { afterEach, describe, expect, it, vi } from "vitest";
import { type PoolEntry, ProcessPool, ProcessPoolRegistry } from "../../packages/opencode/acp/pool";
import { HANDOVER_TIMEOUT_MS } from "../../packages/opencode/constants";

const run = Effect.runPromise;

function entry(name: string) {
  const e = { name, disposed: 0, dispose: async () => void e.disposed++ };
  return e;
}
type Entry = ReturnType<typeof entry>;

describe("ProcessPool", () => {
  it("starts lazily and reports creation only to the caller that installed the slot", async () => {
    const pool = new ProcessPool<Entry>();
    const pending = Deferred.makeUnsafe<Entry>();
    const start = vi.fn(() => Deferred.await(pending));
    const acquire = pool.acquire("k", "f", Effect.suspend(start));
    expect(start).not.toHaveBeenCalled();

    const first = run(acquire);
    const second = run(acquire);
    expect(pool.get("k")).toBeUndefined();
    const value = entry("a");
    await run(Deferred.succeed(pending, value));
    expect(await first).toEqual({ value, created: true });
    expect(await second).toEqual({ value, created: false });
    expect(await run(acquire)).toEqual({ value, created: false });
    expect(start).toHaveBeenCalledTimes(1);
    expect(pool.get("k")).toBe(value);
  });

  it("keeps a shared start alive when the initiating caller is interrupted", async () => {
    const pool = new ProcessPool<Entry>();
    const pending = Deferred.makeUnsafe<Entry>();
    const first = Effect.runFork(pool.acquire("k", "f", Deferred.await(pending)));
    const second = run(pool.acquire("k", "f", Effect.fail(new Error("duplicate start"))));
    await run(Fiber.interrupt(first));
    expect(Exit.hasInterrupts(await run(Fiber.await(first)))).toBe(true);
    const value = entry("a");
    await run(Deferred.succeed(pending, value));
    expect(await second).toEqual({ value, created: false });
    expect(pool.get("k")).toBe(value);
    await pool.disposeAll();
    expect(value.disposed).toBe(1);
  });

  it("installs one replacement and waits for the previous fingerprint to dispose", async () => {
    const pool = new ProcessPool<PoolEntry>();
    const disposing = Promise.withResolvers<void>();
    const dispose = vi.fn(() => disposing.promise);
    let died!: () => void;
    await run(
      pool.acquire(
        "k",
        "f1",
        Effect.succeed({
          dispose,
          onDead: (f: () => void) => {
            died = f;
          },
        }),
      ),
    );
    const start = vi.fn(() => entry("b"));
    const acquire = pool.acquire("k", "f2", Effect.sync(start));
    const replacement = run(acquire);
    const joined = run(acquire);
    expect(start).not.toHaveBeenCalled();
    expect(pool.get("k")).toBeUndefined();
    disposing.resolve();
    const { value, created } = await replacement;
    expect(created).toBe(true);
    expect(await joined).toEqual({ value, created: false });
    expect(dispose).toHaveBeenCalledTimes(1);
    expect(start).toHaveBeenCalledTimes(1);
    died();
    expect(pool.get("k")).toBe(value);
  });

  it("adopts the fingerprint of the actual entry when a legacy session fell back to fresh", async () => {
    const pool = new ProcessPool<PoolEntry>();
    const fresh = { ...entry("fresh"), fingerprint: "fresh" };
    await run(pool.acquire("k", "legacy", Effect.succeed(fresh)));
    const again = await run(pool.acquire("k", "fresh", Effect.fail(new Error("unexpected start"))));
    expect(again.value).toBe(fresh);
    const legacy = await run(pool.acquire("k", "legacy", Effect.succeed(entry("legacy"))));
    expect(legacy.value).not.toBe(fresh);
  });

  it("separates keys and disposes all", async () => {
    const pool = new ProcessPool<Entry>();
    const { value: a } = await run(pool.acquire("k1", "f", Effect.succeed(entry("a"))));
    const { value: b } = await run(pool.acquire("k2", "f", Effect.succeed(entry("b"))));
    expect(a).not.toBe(b);
    await pool.disposeAll();
    expect([a.disposed, b.disposed]).toEqual([1, 1]);
    expect(pool.get("k1")).toBeUndefined();
  });

  it("clears the key when create fails and allows retry", async () => {
    const pool = new ProcessPool<Entry>();
    await expect(run(pool.acquire("k", "f", Effect.fail(new Error("nope"))))).rejects.toThrow("nope");
    expect(pool.get("k")).toBeUndefined();
    const value = entry("retry");
    expect(await run(pool.acquire("k", "f", Effect.succeed(value)))).toEqual({ value, created: true });
  });

  it("release is lazy and tolerates missing or failed entries", async () => {
    const pool = new ProcessPool<Entry>();
    const { value } = await run(pool.acquire("k", "f", Effect.succeed(entry("a"))));
    const release = pool.release("k");
    expect(pool.get("k")).toBe(value);
    await run(release);
    await run(release);
    expect(value.disposed).toBe(1);

    const pending = Deferred.makeUnsafe<Entry, Error>();
    const failing = run(pool.acquire("x", "f", Deferred.await(pending)));
    const released = run(pool.release("x"));
    await run(Deferred.fail(pending, new Error("e")));
    await expect(failing).rejects.toThrow("e");
    await released;
  });

  it("finishes releasing a pending entry once even if the release caller is interrupted", async () => {
    const pool = new ProcessPool<PoolEntry>();
    const pending = Deferred.makeUnsafe<PoolEntry>();
    const acquiring = run(pool.acquire("k", "f", Deferred.await(pending)));
    const releasing = Effect.runFork(pool.release("k"));
    await run(Fiber.interrupt(releasing));
    await run(pool.release("k"));
    const replacement = entry("new");
    await run(pool.acquire("k", "f", Effect.succeed(replacement)));

    const disposed = Promise.withResolvers<void>();
    const dispose = vi.fn(async () => disposed.resolve());
    await run(Deferred.succeed(pending, { dispose }));
    await acquiring;
    await disposed.promise;
    expect(dispose).toHaveBeenCalledTimes(1);
    expect(pool.get("k")).toBe(replacement);
  });

  it("propagates disposal failure without retaining the released entry", async () => {
    const pool = new ProcessPool<PoolEntry>();
    const error = new Error("dispose failed");
    await run(pool.acquire("k", "f", Effect.succeed({ dispose: () => Promise.reject(error) })));
    await expect(run(pool.release("k"))).rejects.toBe(error);
    expect(pool.get("k")).toBeUndefined();
  });

  it("acquires a new fingerprint even if the pending creation fails", async () => {
    const pool = new ProcessPool<Entry>();
    const pending = Deferred.makeUnsafe<Entry, Error>();
    const bad = run(pool.acquire("y", "f1", Deferred.await(pending)));
    const next = run(pool.acquire("y", "f2", Effect.succeed(entry("n"))));
    await run(Deferred.fail(pending, new Error("e")));
    await expect(bad).rejects.toThrow("e");
    const { value } = await next;
    expect(value.name).toBe("n");
    expect(pool.get("y")).toBe(value);
  });
});

describe("ProcessPoolRegistry", () => {
  async function warmUp(pool: ProcessPool<Entry>) {
    const { value } = await run(pool.acquire("s1", "fp", Effect.succeed(entry("warm"))));
    return value;
  }

  afterEach(() => {
    vi.useRealTimers();
  });

  it("lets a new owner reuse warm sessions during handover", async () => {
    vi.useFakeTimers();
    const registry = new ProcessPoolRegistry<Entry>(1_000);
    const h1 = registry.attach();
    const warm = await warmUp(h1.pool);

    await h1.detach();
    await vi.advanceTimersByTimeAsync(500);
    expect(warm.disposed).toBe(0);
    expect(h1.pool.get("s1")).toBe(warm);

    const h2 = registry.attach();
    expect(h2.pool).toBe(h1.pool);
    await vi.advanceTimersByTimeAsync(2_000);
    expect(warm.disposed).toBe(0);
    expect(h2.pool.get("s1")).toBe(warm);

    await h2.detach("shutdown");
    expect(warm.disposed).toBe(1);
  });

  it("disposes pool after handoverMs when no new owner attaches", async () => {
    vi.useFakeTimers();
    const registry = new ProcessPoolRegistry<Entry>();
    const h1 = registry.attach();
    const warm = await warmUp(h1.pool);

    await h1.detach();
    await vi.advanceTimersByTimeAsync(HANDOVER_TIMEOUT_MS - 1);
    expect(warm.disposed).toBe(0);

    await vi.advanceTimersByTimeAsync(1);
    expect(warm.disposed).toBe(1);
    expect(h1.pool.get("s1")).toBeUndefined();
  });

  it("disposes immediately when the last owner shuts down", async () => {
    const registry = new ProcessPoolRegistry<Entry>(60_000);
    const h1 = registry.attach();
    const warm = await warmUp(h1.pool);

    await h1.detach("shutdown");
    expect(warm.disposed).toBe(1);
    expect(h1.pool.get("s1")).toBeUndefined();
  });

  it("counts each owner once and lets the last owner cancel its handover on shutdown", async () => {
    vi.useFakeTimers();
    const registry = new ProcessPoolRegistry<Entry>(1_000);
    const h1 = registry.attach();
    const h2 = registry.attach();
    const warm = await warmUp(h1.pool);

    await h1.detach();
    await h1.detach();
    await vi.advanceTimersByTimeAsync(2_000);
    expect(warm.disposed).toBe(0);

    await h2.detach();
    expect(warm.disposed).toBe(0);
    await Promise.all([h2.detach("shutdown"), h2.detach("shutdown")]);
    expect(warm.disposed).toBe(1);
  });

  it("keeps the pool alive while another owner is attached", async () => {
    vi.useFakeTimers();
    const registry = new ProcessPoolRegistry<Entry>(1_000);
    const h1 = registry.attach();
    const h2 = registry.attach();
    const warm = await warmUp(h1.pool);

    await h1.detach("shutdown");
    expect(warm.disposed).toBe(0);
    await vi.advanceTimersByTimeAsync(2_000);
    expect(warm.disposed).toBe(0);

    await h2.detach("shutdown");
    expect(warm.disposed).toBe(1);
  });

  it("ignores shutdown from an owner replaced during handover", async () => {
    vi.useFakeTimers();
    const registry = new ProcessPoolRegistry<Entry>(1_000);
    const h1 = registry.attach();
    const warm = await warmUp(h1.pool);
    await h1.detach();

    const h2 = registry.attach();
    await h2.detach();

    await h1.detach("shutdown");
    expect(warm.disposed).toBe(0);

    await vi.advanceTimersByTimeAsync(1_000);
    expect(warm.disposed).toBe(1);
  });

  it.each(["handover", "shutdown"] as const)(
    "an owner detached for %s cannot cancel another owner's handover",
    async (reason) => {
      vi.useFakeTimers();
      const registry = new ProcessPoolRegistry<Entry>(1_000);
      const first = registry.attach();
      const last = registry.attach();
      const warm = await warmUp(first.pool);

      await first.detach(reason);
      await last.detach();
      await first.detach("shutdown");
      expect(warm.disposed).toBe(0);
      await vi.advanceTimersByTimeAsync(1_000);
      expect(warm.disposed).toBe(1);
    },
  );

  it("disposes new sessions even while a previous shutdown is pending", async () => {
    const registry = new ProcessPoolRegistry<PoolEntry>(1_000);
    const pending = Promise.withResolvers<void>();
    const s1 = { dispose: vi.fn(() => pending.promise) };
    const s2 = { dispose: vi.fn(async () => {}) };
    const h1 = registry.attach();
    await run(h1.pool.acquire("s1", "fp", Effect.succeed(s1)));
    const d1 = h1.detach("shutdown");
    await vi.waitFor(() => expect(s1.dispose).toHaveBeenCalledTimes(1));

    const h2 = registry.attach();
    await run(h2.pool.acquire("s2", "fp", Effect.succeed(s2)));
    const d2 = h2.detach("shutdown");
    await vi.waitFor(() => expect(s2.dispose).toHaveBeenCalledTimes(1));
    expect(h2.pool.get("s2")).toBeUndefined();

    pending.resolve();
    await Promise.all([d1, d2]);
    expect(s1.dispose).toHaveBeenCalledTimes(1);
    expect(s2.dispose).toHaveBeenCalledTimes(1);
  });

  it("swallows pool.disposeAll rejection when handover timer fires", async () => {
    vi.useFakeTimers();
    const unhandled: unknown[] = [];
    const onUnhandled = (reason: unknown) => unhandled.push(reason);
    process.on("unhandledRejection", onUnhandled);
    try {
      const registry = new ProcessPoolRegistry<Entry>(50);
      const h1 = registry.attach();
      vi.spyOn(h1.pool, "disposeAll").mockRejectedValueOnce(new Error("timer dispose boom"));

      await h1.detach();
      await vi.advanceTimersByTimeAsync(50);
      expect(unhandled).toEqual([]);
    } finally {
      process.off("unhandledRejection", onUnhandled);
    }
  });
});
