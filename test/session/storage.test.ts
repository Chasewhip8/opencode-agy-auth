import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import type { StorageDomain } from "@opencode/plugin/effect/storage";
import { Effect, Fiber, Latch, type Schema } from "effect";
import { describe, expect, it, onTestFinished, vi } from "vitest";
import type { SessionRecord, SessionStoreLike } from "../../packages/opencode/session/record";
import { CatalogCache, migrateSessions, StorageSessionStore } from "../../packages/opencode/session/storage";
import { canResumeSession } from "../../packages/opencode/session/sync";
import { memoryStorage, SessionStore } from "../fixtures/session-store";
import { tempDir } from "../fixtures/temp-dir";

const month = 30 * 24 * 60 * 60 * 1000;

function makeRecord(overrides: Partial<SessionRecord> = {}): SessionRecord {
  return {
    agySessionId: "agy-1",
    fingerprint: "fp-1",
    messageHashes: ["h1", "h2"],
    interrupted: false,
    updatedAt: Date.now(),
    ...overrides,
  };
}

async function legacyFile(contents?: string) {
  const dir = tempDir("agy-sessions-");
  const file = path.join(dir, "sessions.json");
  if (contents !== undefined) await writeFile(file, contents);
  return file;
}

describe("StorageSessionStore", () => {
  it("runs lazy session effects against the same storage when a fixture path is reopened", async () => {
    const id = "ses-1";
    const path = await legacyFile();
    const store: SessionStoreLike = new SessionStore(path);
    const reopened = new SessionStore(path);
    const record = makeRecord();
    await Effect.runPromise(
      Effect.gen(function* () {
        const write = store.set(id, record);
        const read = reopened.get(id);
        expect(yield* read).toBeUndefined();
        yield* write;
        const remove = store.delete(id);
        expect(yield* read).toEqual(record);
        yield* remove;
        expect(yield* read).toBeUndefined();
      }),
    );
  });

  it("reads, writes, expires records past 30 days, and deletes under sessions/<id>", async () => {
    let now = 1_700_000_000_000;
    const { storage, map } = memoryStorage();
    await Effect.runPromise(migrateSessions(storage, await legacyFile()));
    const store = new StorageSessionStore(storage, () => now);
    const full = makeRecord({
      authKey: "oauth-personal:none",
      submittedHashes: ["h1"],
      pendingTurn: true,
      deliveredCount: 1,
      updatedAt: now,
    });
    await Effect.runPromise(
      Effect.gen(function* () {
        yield* store.set("ses-1", full);
        expect(map.get("sessions/ses-1")).toEqual(full);
        expect(yield* store.get("ses-1")).toEqual(full);
        expect(yield* store.get("missing")).toBeUndefined();

        now += month;
        expect(yield* store.get("ses-1")).toEqual(full);
        now++;
        expect(yield* store.get("ses-1")).toBeUndefined();
        expect(map.has("sessions/ses-1")).toBe(false);
        yield* store.set("ses-2", makeRecord({ updatedAt: now }));
        yield* store.delete("ses-2");
        expect(map.has("sessions/ses-2")).toBe(false);
        expect(yield* store.get("ses-2")).toBeUndefined();
      }),
    );
  });

  it("keeps all four project mappings when separate registrations write concurrently", async () => {
    const { storage } = memoryStorage();
    const ready = Latch.makeUnsafe();
    const records = Array.from({ length: 4 }, (_, i) => makeRecord({ agySessionId: `agy-${i}` }));
    let writers = 0;
    const writes = records.map((record, i) => {
      const store = new StorageSessionStore({
        ...storage,
        set: (key, value) =>
          Effect.gen(function* () {
            if (++writers === records.length) yield* ready.open;
            yield* ready.await;
            yield* storage.set(key, value);
          }),
      });
      return store.set(`ses-${i}`, record);
    });
    await Effect.runPromise(Effect.all(writes, { concurrency: "unbounded" }));
    const reopened = new StorageSessionStore({ ...storage });
    const reads = records.map((_, i) => reopened.get(`ses-${i}`));
    expect(await Effect.runPromise(Effect.all(reads))).toEqual(records);
  });

  it("interrupts a blocked store write with its caller and releases that key for the next turn", async () => {
    const { storage } = memoryStorage();
    const started = Latch.makeUnsafe();
    const blocked = new StorageSessionStore({
      ...storage,
      set: () => Effect.andThen(started.open, Effect.never),
    });
    const next = new StorageSessionStore(storage);
    const fresh = makeRecord({ agySessionId: "next" });
    await Effect.runPromise(
      Effect.gen(function* () {
        const writer = yield* Effect.forkChild(blocked.set("id", makeRecord()));
        yield* started.await;
        yield* Fiber.interrupt(writer);
        yield* next.set("id", fresh);
        expect(yield* next.get("id")).toEqual(fresh);
      }),
    );
  });

  it("accepts prior serialized records, but rejects corrupt JSON and invalid fields", async () => {
    const valid = makeRecord();
    const bad: Schema.Json[] = [
      "{not json",
      [],
      null,
      { ...valid, agySessionId: "" },
      { ...valid, fingerprint: 123 },
      { ...valid, messageHashes: [123] },
      { ...valid, interrupted: "no" },
      { ...valid, updatedAt: "soon" },
      { ...valid, authKey: 42 },
      { ...valid, submittedHashes: [null] },
      { ...valid, pendingTurn: 1 },
      { ...valid, deliveredCount: -1 },
      { ...valid, deliveredCount: 1.5 },
    ];
    const { storage, map } = memoryStorage({ "sessions/id": JSON.stringify(valid) });
    const store = new StorageSessionStore(storage);
    await Effect.runPromise(
      Effect.gen(function* () {
        expect(yield* store.get("id")).toEqual(valid);
        for (const invalid of bad) {
          map.set("sessions/id", invalid);
          expect(yield* store.get("id")).toBeUndefined();
        }
      }),
    );
  });

  it.each([
    { pendingTurn: true, interrupted: true, deliveredCount: 1 },
    { pendingTurn: true, deliveredCount: 3 },
    { pendingTurn: false, deliveredCount: 1 },
  ])("discards an inconsistent checkpoint instead of guessing which messages were sent: %o", async (state) => {
    const invalid = { ...makeRecord(), ...state };
    const { storage } = memoryStorage({ "sessions/id": invalid });
    const store = new StorageSessionStore(storage);
    expect(await Effect.runPromise(store.get("id"))).toBeUndefined();
    await Effect.runPromise(migrateSessions(storage, await legacyFile(JSON.stringify({ old: invalid }))));
    expect(await Effect.runPromise(store.get("old"))).toBeUndefined();
  });

  it("does not fail turns on host defects or synchronous storage errors", async () => {
    const file = await legacyFile();
    const defect = () => Effect.die(new Error("storage error"));
    const throws = (): never => {
      throw new Error("storage error");
    };
    for (const broken of [defect, throws]) {
      const storage = { ...memoryStorage().storage, get: broken, set: broken, remove: broken };
      const store = new StorageSessionStore(storage);
      const cache = new CatalogCache(storage);
      await Effect.runPromise(
        Effect.gen(function* () {
          expect(yield* migrateSessions(storage, file)).toBeUndefined();
          expect(yield* store.get("id")).toBeUndefined();
          expect(yield* store.set("id", makeRecord())).toBeUndefined();
          expect(yield* store.delete("id")).toBeUndefined();
          expect(yield* cache.load("none")).toBeUndefined();
          expect(yield* cache.save("none", [{ modelId: "m1" }])).toBeUndefined();
        }),
      );
    }
    const { storage } = memoryStorage({ "sessions/id": { ...makeRecord({ updatedAt: 0 }) } });
    await Effect.runPromise(migrateSessions(storage, file));
    const store = new StorageSessionStore({ ...storage, remove: defect });
    await expect(Effect.runPromise(store.get("id"))).resolves.toBeUndefined();
    await expect(Effect.runPromise(store.delete("id"))).resolves.toBeUndefined();
  });
});

describe("migrateSessions", () => {
  it("imports the deployed path once without modifying the file, overwriting records or reviving deletes", async () => {
    const root = path.dirname(await legacyFile());
    vi.stubEnv("XDG_DATA_HOME", root);
    onTestFinished(() => {
      vi.unstubAllEnvs();
    });
    const dir = path.join(root, "opencode", "agy-acp");
    await mkdir(dir, { recursive: true });
    const file = path.join(dir, "sessions.json");
    const old = makeRecord({
      messageHashes: [
        "33d30d630e2c7271b34dd20dd53e3f4a2a74f501e0e3a20e9961c935f8d2e45f",
        "0916350bf9ad5f72e28c7969cbb9c6be4ceafcda376e517a9467bad070d2e116",
      ],
      authKey: "oauth-personal:none",
    });
    const fresh = makeRecord({ agySessionId: "newer", updatedAt: old.updatedAt + 1 });
    const snapshot = JSON.stringify({
      "": old,
      malformed: { ...old, messageHashes: [null] },
      expired: { ...old, updatedAt: old.updatedAt - month - 1 },
      existing: old,
      good: { ...old, extra: "not part of a session" },
    });
    await writeFile(file, snapshot);
    const { storage, map } = memoryStorage({ "sessions/existing": { ...fresh } });
    await Effect.runPromise(migrateSessions(storage));
    const store = new StorageSessionStore(storage);
    expect(map.get("sessions/good")).toEqual(old);
    expect([...map.keys()].filter((key) => key.startsWith("sessions/")).sort()).toEqual([
      "sessions/existing",
      "sessions/good",
    ]);
    expect(await Effect.runPromise(store.get("existing"))).toEqual(fresh);
    expect(
      canResumeSession(
        await Effect.runPromise(store.get("good")),
        [
          { role: "user", content: [{ type: "text", text: "start" }] },
          {
            role: "assistant",
            content: [
              { type: "reasoning", text: "thought" },
              { type: "text", text: "fi" },
              { type: "text", text: "nal" },
            ],
          },
          { role: "user", content: [{ type: "text", text: "continue" }] },
        ],
        "fp-1",
      ),
    ).toBe(true);
    await Effect.runPromise(store.delete("good"));
    await Effect.runPromise(migrateSessions({ ...storage }));
    expect(await Effect.runPromise(store.get("good"))).toBeUndefined();
    expect(await readFile(file, "utf8")).toBe(snapshot);
  });

  it("serializes registrations and cannot clobber a write between the migration check and commit", async () => {
    const old = makeRecord();
    const fresh = makeRecord({ agySessionId: "newer" });
    const file = await legacyFile(JSON.stringify({ shared: old }));
    const { storage } = memoryStorage();
    const checked = Latch.makeUnsafe();
    const release = Latch.makeUnsafe();
    let imports = 0;
    const facade: StorageDomain = {
      ...storage,
      set: (key, value) =>
        Effect.gen(function* () {
          if (key === "sessions/shared") {
            imports++;
            yield* checked.open;
            yield* release.await;
          }
          yield* storage.set(key, value);
        }),
    };
    const registrations = Array.from({ length: 4 }, () => migrateSessions({ ...facade }, file));
    await Effect.runPromise(
      Effect.gen(function* () {
        const importing = yield* Effect.forkChild(Effect.all(registrations, { concurrency: "unbounded" }));
        yield* checked.await;
        const store = new StorageSessionStore({ ...storage });
        const update = yield* Effect.forkChild(store.set("shared", fresh), { startImmediately: true });
        // An independent project can still persist while this key is paused.
        yield* store.set("other", makeRecord());
        yield* release.open;
        yield* Fiber.join(importing);
        yield* Fiber.join(update);
        expect(imports).toBe(1);
        expect(yield* store.get("shared")).toEqual(fresh);
      }),
    );
  });

  it("can retry a partial import without restoring an entry deleted before retry", async () => {
    const first = makeRecord();
    const second = makeRecord({ agySessionId: "agy-2" });
    const third = makeRecord({ agySessionId: "agy-3" });
    const file = await legacyFile(JSON.stringify({ first, second, third }));
    const { storage } = memoryStorage();
    const failing: StorageDomain = {
      ...storage,
      set: (key, value) => (key === "sessions/second" ? Effect.die("offline") : storage.set(key, value)),
    };
    const store = new StorageSessionStore(storage);
    await Effect.runPromise(
      Effect.gen(function* () {
        yield* migrateSessions(failing, file);
        expect(yield* store.get("first")).toEqual(first);
        expect(yield* store.get("second")).toBeUndefined();
        expect(yield* store.get("third")).toEqual(third);
        yield* store.delete("first");
        yield* migrateSessions(storage, file);
        expect(yield* store.get("first")).toBeUndefined();
        expect(yield* store.get("second")).toEqual(second);
      }),
    );
  });

  it("releases migration locks on interruption so another registration can finish", async () => {
    const record = makeRecord();
    const file = await legacyFile(JSON.stringify({ shared: record }));
    const { storage } = memoryStorage();
    const started = Promise.withResolvers<void>();
    const signal = new AbortController();
    const blocked: StorageDomain = {
      ...storage,
      set: () =>
        Effect.andThen(
          Effect.sync(() => started.resolve()),
          Effect.never,
        ),
    };
    const first = Effect.runPromiseExit(migrateSessions(blocked, file), { signal: signal.signal });
    await started.promise;
    signal.abort();
    expect((await first)._tag).toBe("Failure");
    await Effect.runPromise(migrateSessions(storage, file));
    expect(await Effect.runPromise(new StorageSessionStore(storage).get("shared"))).toEqual(record);
  });

  it("tolerates a missing, unreadable or corrupt snapshot without falling back to it during turns", async () => {
    const missing = await legacyFile();
    for (const file of [missing, path.dirname(missing), await legacyFile("{oops"), await legacyFile("[]")]) {
      const { storage } = memoryStorage();
      await expect(Effect.runPromise(migrateSessions(storage, file))).resolves.toBeUndefined();
      if (file === missing) await writeFile(file, JSON.stringify({ id: makeRecord() }));
      expect(await Effect.runPromise(new StorageSessionStore(storage).get("id"))).toBeUndefined();
    }
  });
});

describe("CatalogCache", () => {
  it("saves and loads per-identity model lists including context limits and hidden flags as Effects", async () => {
    const { storage, map } = memoryStorage();
    const cache = new CatalogCache(storage);
    const accountA = [
      { modelId: "gemini-4-neon-high", name: "Gemini 4", contextLimit: 1_048_576 },
      { modelId: "gemini-3-old", name: "Gemini 3", contextLimit: 500_000, hidden: true },
      { modelId: "m-minimal" },
    ];
    const accountB = [{ modelId: "claude-sonnet-4-6", name: "Claude", contextLimit: 1_000_000 }];
    const save = cache.save("none", accountA);
    expect(map.size).toBe(0);
    await Effect.runPromise(
      Effect.gen(function* () {
        expect(yield* cache.load("none")).toBeUndefined();
        yield* save;
        yield* cache.save("credential:c1#key:abc", accountB);
        expect(map.get("catalog/none")).toEqual(accountA);
        expect(yield* cache.load("none")).toEqual(accountA);
        expect(yield* cache.load("credential:c1#key:abc")).toEqual(accountB);
      }),
    );
  });

  it("accepts serialized catalogs and ignores corrupt, incomplete or duplicate model lists", async () => {
    const bad: Schema.Json[] = [
      "{broken",
      { modelId: "m1" },
      null,
      ["m1"],
      [{ modelId: "" }],
      [{ name: "No ID" }],
      [{ modelId: "m1", name: 123 }],
      [{ modelId: "m1", contextLimit: 0 }],
      [{ modelId: "m1", contextLimit: 1.5 }],
      [{ modelId: "m1", hidden: "yes" }],
      [{ modelId: "m1" }, { modelId: "m1" }],
    ];
    const models = [{ modelId: "m1" }];
    const { storage, map } = memoryStorage({ "catalog/test": JSON.stringify(models) });
    const cache = new CatalogCache(storage);
    await expect(Effect.runPromise(cache.load("test"))).resolves.toEqual(models);
    for (const payload of bad) {
      map.set("catalog/test", payload);
      await expect(Effect.runPromise(cache.load("test"))).resolves.toBeUndefined();
    }
  });
});
