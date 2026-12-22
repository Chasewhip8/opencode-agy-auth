import { readFile } from "node:fs/promises";
import path from "node:path";
import type { StorageDomain } from "@opencode/plugin/effect/storage";
import { Clock, Effect, Option, Schema } from "effect";
import { agyAcpDataDir } from "./constants";
import type { PersistedModel } from "./register-catalog";
import { takeSession } from "./session-lock";
import { SESSION_MAX_AGE_MS, type SessionRecord, type SessionStoreLike } from "./session-sync";

const MIGRATED = "migrations/sessions.json";
const sessionKey = (id: string) => `sessions/${id}`;
const catalogKey = (identity: string) => `catalog/${identity}`;

const Hashes = Schema.mutable(Schema.Array(Schema.String));
const Session = Schema.Struct({
  agySessionId: Schema.NonEmptyString,
  fingerprint: Schema.String,
  authKey: Schema.optionalKey(Schema.String),
  messageHashes: Hashes,
  interrupted: Schema.Boolean,
  submittedHashes: Schema.optionalKey(Hashes),
  pendingTurn: Schema.optionalKey(Schema.Boolean),
  deliveredCount: Schema.optionalKey(Schema.Int.check(Schema.isGreaterThanOrEqualTo(0))),
  updatedAt: Schema.Finite,
});
const Catalog = Schema.mutable(Schema.Array(Schema.Struct({
  modelId: Schema.NonEmptyString,
  name: Schema.optionalKey(Schema.String),
  contextLimit: Schema.optionalKey(Schema.Int.check(Schema.isGreaterThan(0))),
  hidden: Schema.optionalKey(Schema.Boolean),
})));

const decodeFile = Schema.decodeOption(Schema.fromJsonString(Schema.Record(Schema.String, Schema.Unknown)));
const decodeEntry = Schema.decodeUnknownOption(Session);
// The initial v2 adapter stored JSON strings. New writes use host JSON values directly.
const decodeSession = Schema.decodeUnknownOption(Schema.Union([Session, Schema.fromJsonString(Session)]));
const decodeCatalog = Schema.decodeUnknownOption(Schema.Union([Catalog, Schema.fromJsonString(Catalog)]));

// Different locations get different storage objects for the same plugin ID.
// Share the lock owner, not the storage facade, across those registrations.
const storageLocks = {};

function withKey<A, E>(key: string, action: () => Effect.Effect<A, E>): Effect.Effect<A, E> {
  return Effect.scoped(Effect.andThen(takeSession(storageLocks, key), action));
}

// StorageDomain has no typed error channel. Degrade host defects to cache
// misses, without swallowing interruption when the plugin scope closes.
function bestEffort<A>(action: Effect.Effect<A>): Effect.Effect<A | undefined> {
  return action.pipe(Effect.catchDefect(() => Effect.succeed(undefined)));
}

/** Import the read-only 1.6.1 snapshot once. A failed import can retry on the next setup. */
export function migrateSessions(
  storage: StorageDomain,
  filePath = path.join(agyAcpDataDir(), "sessions.json"),
): Effect.Effect<void> {
  const migrate = withKey(MIGRATED, () => Effect.gen(function* () {
    if ((yield* storage.get(MIGRATED)) === true) return;
    const source = yield* Effect.tryPromise({
      try: (signal) => readFile(filePath, { encoding: "utf8", signal }),
      catch: (error) => error,
    }).pipe(Effect.catch((error) =>
      error instanceof Error && "code" in error && error.code === "ENOENT"
        ? Effect.succeed("{}")
        : Effect.fail(error),
    ));
    const entries = decodeFile(source);
    if (Option.isNone(entries)) return;
    const cutoff = (yield* Clock.currentTimeMillis) - SESSION_MAX_AGE_MS;
    let complete = true;
    for (const [id, raw] of Object.entries(entries.value)) {
      const record = Option.getOrUndefined(decodeEntry(raw));
      if (!id || !record || record.updatedAt < cutoff) continue;
      const key = sessionKey(id);
      const imported = yield* withKey(key, () => Effect.gen(function* () {
        if ((yield* storage.get(key)) === undefined) yield* storage.set(key, record);
        return true;
      })).pipe(bestEffort);
      if (!imported) complete = false;
    }
    if (complete) yield* storage.set(MIGRATED, true);
  }));
  return migrate.pipe(Effect.ignore, bestEffort);
}

function removeSession(storage: StorageDomain, key: string): Effect.Effect<void> {
  return Effect.gen(function* () {
    // A prior migration may have stopped before writing the completion marker.
    // Leave a tombstone only in that case, so a retry cannot resurrect this ID.
    if ((yield* storage.get(MIGRATED)) !== true) yield* storage.set(key, null);
    else yield* storage.remove(key);
  });
}

/** Keep each read/expiry or write in the caller's fiber under one per-session lock. */
export class StorageSessionStore implements SessionStoreLike {
  constructor(
    private readonly storage: StorageDomain,
    private readonly now?: () => number,
  ) {}

  get(id: string): Effect.Effect<SessionRecord | undefined> {
    const { storage, now } = this;
    const key = sessionKey(id);
    return withKey(key, () => Effect.gen(function* () {
      const record = Option.getOrUndefined(decodeSession(yield* storage.get(key)));
      if (!record) return undefined;
      const timestamp = now ? now() : yield* Clock.currentTimeMillis;
      if (record.updatedAt >= timestamp - SESSION_MAX_AGE_MS) return record;
      yield* removeSession(storage, key);
      return undefined;
    })).pipe(bestEffort);
  }

  set(id: string, record: SessionRecord): Effect.Effect<void> {
    const key = sessionKey(id);
    return withKey(key, () => this.storage.set(key, { ...record })).pipe(bestEffort);
  }

  delete(id: string): Effect.Effect<void> {
    const key = sessionKey(id);
    return withKey(key, () => removeSession(this.storage, key)).pipe(bestEffort);
  }
}

/** Per-identity model catalog including learned limits and deprecated models. */
export class CatalogCache {
  constructor(private readonly storage: StorageDomain) {}

  load(identity: string): Effect.Effect<PersistedModel[] | undefined> {
    const { storage } = this;
    return Effect.gen(function* () {
      const models = Option.getOrUndefined(decodeCatalog(yield* storage.get(catalogKey(identity))));
      if (!models || new Set(models.map((model) => model.modelId)).size !== models.length) return undefined;
      return models;
    }).pipe(bestEffort);
  }

  save(identity: string, models: readonly PersistedModel[]): Effect.Effect<void> {
    return Effect.suspend(() => this.storage.set(catalogKey(identity), models.map((model) => ({ ...model }))))
      .pipe(bestEffort);
  }
}
