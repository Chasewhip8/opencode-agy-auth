import { type Effect, Schema } from "effect";

export const SESSION_MAX_AGE_MS = 30 * 24 * 60 * 60 * 1000;

const Hashes = Schema.mutable(Schema.Array(Schema.String));
export const SessionRecord = Schema.Struct({
  agySessionId: Schema.NonEmptyString,
  fingerprint: Schema.String,
  authKey: Schema.optionalKey(Schema.String),
  messageHashes: Hashes,
  interrupted: Schema.Boolean,
  submittedHashes: Schema.optionalKey(Hashes),
  pendingTurn: Schema.optionalKey(Schema.Boolean),
  deliveredCount: Schema.optionalKey(Schema.Int.check(Schema.isGreaterThanOrEqualTo(0))),
  updatedAt: Schema.Finite,
}).check(
  Schema.makeFilter(({ interrupted, pendingTurn, deliveredCount, messageHashes }) =>
    pendingTurn
      ? !interrupted && (deliveredCount === undefined || deliveredCount <= messageHashes.length)
      : deliveredCount === undefined,
  ),
);
export type SessionRecord = typeof SessionRecord.Type;

export interface SessionStoreLike {
  get(id: string): Effect.Effect<SessionRecord | undefined, Error>;
  set(id: string, record: SessionRecord): Effect.Effect<void, Error>;
  delete(id: string): Effect.Effect<void, Error>;
}

export function interruptRecord(
  agySessionId: string,
  fingerprint: string,
  previous: SessionRecord | undefined,
  submittedHashes?: string[],
): SessionRecord {
  const messageHashes = previous?.messageHashes ?? [];
  // Deferred input lives only in the warm process. A restart must replay it.
  const hasUnsentInput = previous?.deliveredCount !== undefined && previous.deliveredCount < messageHashes.length;
  return {
    agySessionId,
    fingerprint,
    ...(previous?.authKey !== undefined && { authKey: previous.authKey }),
    messageHashes,
    interrupted: true,
    ...(!hasUnsentInput && submittedHashes?.length && { submittedHashes }),
    updatedAt: Date.now(),
  };
}
