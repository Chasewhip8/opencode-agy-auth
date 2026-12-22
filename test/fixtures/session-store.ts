import type { StorageDomain } from "@opencode/plugin/effect/storage";
import { Effect, type Schema } from "effect";
import { StorageSessionStore } from "../../packages/opencode/session/storage";

export function memoryStorage(initial: Record<string, Schema.Json> = {}) {
  const map = new Map(Object.entries(initial));
  const storage: StorageDomain = {
    get: (key) => Effect.sync(() => structuredClone(map.get(key))),
    set: (key, value) =>
      Effect.sync(() => {
        map.set(key, structuredClone(value));
      }),
    remove: (key) =>
      Effect.sync(() => {
        map.delete(key);
      }),
    scan: ({ prefix, after, limit }) =>
      Effect.sync(() => {
        const keys = [...map.keys()].filter((key) => key.startsWith(prefix) && (!after || key > after)).sort();
        const page = keys.slice(0, limit);
        const entries = page.map((key) => ({ key, value: structuredClone(map.get(key)!) }));
        return page.length < keys.length ? { entries, next: page[page.length - 1]! } : { entries };
      }),
  };
  return { storage, map };
}

const storesByPath = new Map<string, StorageDomain>();
export class SessionStore extends StorageSessionStore {
  constructor(readonly filePath: string) {
    const storage = storesByPath.get(filePath) ?? memoryStorage().storage;
    storesByPath.set(filePath, storage);
    super(storage);
  }
}
