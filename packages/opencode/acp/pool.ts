import { Deferred, Effect, Exit, Fiber } from "effect";
import { HANDOVER_TIMEOUT_MS } from "../constants";

export interface PoolEntry {
  readonly fingerprint?: string;
  dispose(): Promise<void>;
  onDead?(listener: () => void): void;
}

interface Slot<T> {
  fingerprint: string;
  ready: Deferred.Deferred<T, Error>;
  value?: T;
}

const disposeSlot = Effect.fnUntraced(function* <T extends PoolEntry>(slot: Slot<T>) {
  // A failed creation has nothing to dispose. Disposal failures still propagate.
  const result = yield* Effect.exit(Deferred.await(slot.ready));
  if (Exit.isFailure(result)) return;
  yield* Effect.tryPromise({
    try: () => result.value.dispose(),
    catch: (error) => (error instanceof Error ? error : new Error(String(error))),
  });
});

export class ProcessPool<T extends PoolEntry> {
  private readonly slots = new Map<string, Slot<T>>();

  acquire(
    key: string,
    fingerprint: string,
    create: Effect.Effect<T, Error>,
  ): Effect.Effect<{ value: T; created: boolean }, Error> {
    // Publish the slot and start its worker together. Only the wait belongs to the caller.
    return Effect.uninterruptibleMask((restore) => {
      const existing = this.slots.get(key);
      if (existing?.fingerprint === fingerprint) {
        return restore(Effect.map(Deferred.await(existing.ready), (value) => ({ value, created: false })));
      }

      const slot: Slot<T> = { fingerprint, ready: Deferred.makeUnsafe<T, Error>() };
      this.slots.set(key, slot);
      const evict = () => {
        if (this.slots.get(key) === slot) this.slots.delete(key);
      };
      const start = Effect.gen(function* () {
        if (existing) yield* disposeSlot(existing);
        const value = yield* create;
        slot.value = value;
        slot.fingerprint = value.fingerprint ?? fingerprint;
        value.onDead?.(evict);
        return value;
      }).pipe(Effect.onError(() => Effect.sync(evict)));

      return Effect.andThen(
        Effect.forkDetach(Deferred.complete(slot.ready, start), { startImmediately: true }),
        restore(Effect.map(Deferred.await(slot.ready), (value) => ({ value, created: true }))),
      );
    });
  }

  get(key: string): T | undefined {
    return this.slots.get(key)?.value;
  }

  release(key: string): Effect.Effect<void, Error> {
    return Effect.uninterruptibleMask((restore) => {
      const slot = this.slots.get(key);
      if (!slot) return Effect.void;
      this.slots.delete(key);
      // Once removed, no other caller can finish disposing a pending entry.
      return Effect.flatMap(Effect.forkDetach(disposeSlot(slot), { startImmediately: true }), (fiber) =>
        restore(Fiber.join(fiber)),
      );
    });
  }

  async disposeAll(): Promise<void> {
    const slots = [...this.slots.values()];
    this.slots.clear();
    await Promise.all(slots.map((slot) => Effect.runPromise(disposeSlot(slot))));
  }
}

export interface PoolAttachment<T extends PoolEntry> {
  readonly pool: ProcessPool<T>;
  detach(reason?: "handover" | "shutdown"): Promise<void>;
}

export class ProcessPoolRegistry<T extends PoolEntry> {
  readonly pool = new ProcessPool<T>();
  private owners = 0;
  private handoverTimer: ReturnType<typeof setTimeout> | undefined;
  private activeDispose: Promise<void> | undefined;
  private attachEpoch = 0;

  constructor(private readonly handoverMs: number = HANDOVER_TIMEOUT_MS) {}

  attach(): PoolAttachment<T> {
    this.cancelHandover();
    this.owners++;
    this.attachEpoch++;
    let detached = false;
    let lastOwnerEpoch: number | undefined;
    let shutdown: Promise<void> | undefined;

    return {
      pool: this.pool,
      detach: (reason = "handover"): Promise<void> => {
        if (!detached) {
          detached = true;
          this.owners--;
          if (this.owners > 0) return Promise.resolve();
          lastOwnerEpoch = this.attachEpoch;
          if (reason === "handover") this.armHandover();
        }

        // Only the last owner can upgrade its handover to shutdown, and only until the next attach.
        if (reason !== "shutdown") return Promise.resolve();
        if (shutdown) return shutdown;
        if (lastOwnerEpoch !== this.attachEpoch) return Promise.resolve();
        this.cancelHandover();
        shutdown = this.disposePool();
        return shutdown;
      },
    };
  }

  private disposePool(): Promise<void> {
    const prev = this.activeDispose;
    const current = this.pool.disposeAll();
    const combined = prev ? Promise.all([prev.catch(() => {}), current]).then(() => {}) : current;
    const tracked: Promise<void> = combined.finally(() => {
      if (this.activeDispose === tracked) this.activeDispose = undefined;
    });
    this.activeDispose = tracked;
    return tracked;
  }

  private armHandover(): void {
    this.handoverTimer = setTimeout(() => {
      this.handoverTimer = undefined;
      void this.disposePool().catch(() => {});
    }, this.handoverMs);
    this.handoverTimer.unref?.();
  }

  private cancelHandover(): void {
    if (!this.handoverTimer) return;
    clearTimeout(this.handoverTimer);
    this.handoverTimer = undefined;
  }
}
