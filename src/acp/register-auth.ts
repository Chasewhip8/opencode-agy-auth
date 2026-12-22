import { createHash } from "node:crypto";
import type { Plugin } from "@opencode/plugin/effect";
import type { IntegrationMethodRegistration } from "@opencode/plugin/effect/integration";
import { Effect } from "effect";
import { AGY_ACP_PROVIDER_ID } from "./constants";
import type { AgyAuthMethod } from "./process";
import { AGY_ACP_PROVIDER_NAME } from "./register-catalog";

function externalMethod(
  id: Exclude<AgyAuthMethod, "gemini-api-key">,
  label: string,
  title: string,
  description: string,
) {
  return {
    integrationID: AGY_ACP_PROVIDER_ID,
    method: {
      id,
      type: "external",
      label,
      form: [{ key: "confirmed", type: "boolean", title, description, default: true }],
    },
  } as const satisfies IntegrationMethodRegistration;
}

/**
 * Auth methods, mapped to agy's ACP `authMethods`. Google login methods are
 * external: the user signs in with agy itself (`agy login`, or `agy` on older
 * versions) and the plugin never touches agy's OAuth tokens. OpenCode's
 * `type: "command"` auth treats stdout as a stored API key (`Credential.Key`)
 * and closes stdin, so it cannot run interactive CLI sign-in. The API key is
 * stored by OpenCode (method type `key`).
 */
export const AGY_ACP_AUTH_METHODS = [
  externalMethod(
    "oauth-personal",
    "Google login (personal account, via agy)",
    "Sign in with agy",
    'Run "agy login" (or "agy" on older versions) in a terminal and sign in with your Google account, then confirm here.',
  ),
  externalMethod(
    "oauth-business",
    "Google login (Gemini Enterprise / Workspace, via agy)",
    "Sign in with agy",
    'Run "agy login" (or "agy" on older versions) in a terminal and sign in with your Gemini Enterprise or Workspace account, then confirm here.',
  ),
  { integrationID: AGY_ACP_PROVIDER_ID, method: { type: "key", label: "Gemini API key" } },
  externalMethod(
    "agent-platform",
    "Vertex AI / Agent Platform (Application Default Credentials)",
    "Use Application Default Credentials",
    'Run "gcloud auth application-default login" (or set GOOGLE_APPLICATION_CREDENTIALS) and configure the Google Cloud project for agy, then confirm here. Nothing is stored by OpenCode.',
  ),
] as const satisfies readonly IntegrationMethodRegistration[];

export const registerIntegration = Effect.fn("agy.registerIntegration")(function* (ctx: Plugin.Context) {
  yield* ctx.integration.transform((editor) => {
    editor.update(AGY_ACP_PROVIDER_ID, (integration) => {
      integration.name = AGY_ACP_PROVIDER_NAME;
    });
    for (const registration of AGY_ACP_AUTH_METHODS) editor.method.update(registration);
  });
});

export interface ResolvedAuth {
  /**
   * Non-secret identity of the active credential; changes on connection or key
   * switch. Holds a truncated SHA-256 of an API key, never the key itself.
   */
  identity: string;
  connection: Effect.Success<ReturnType<Plugin.Context["integration"]["connection"]["active"]>>;
  method: AgyAuthMethod;
  apiKey?: string;
}

function unavailable() {
  return new Error("Cannot resolve the selected Antigravity credential. Reconnect google-agy-acp in OpenCode.");
}

/** Only an explicitly disconnected host may fall back to agy's own login. */
export const resolveAuth = Effect.fn("agy.resolveAuth")(function* (
  ctx: Plugin.Context,
): Effect.fn.Return<ResolvedAuth, Error> {
  const api = ctx.integration.connection;
  const connection = yield* api.active(AGY_ACP_PROVIDER_ID);
  if (connection === undefined) return { identity: "none", connection: undefined, method: "oauth-personal" };
  const credential = yield* api.resolve(connection).pipe(Effect.mapError(unavailable));
  const identity = connection.type === "credential" ? `credential:${connection.id}` : `env:${connection.name}`;
  const kind = connection.type === "credential" ? connection.method : "key";
  if (kind === "key" && credential?.type === "key" && credential.key?.trim()) {
    const keyId = createHash("sha256").update(credential.key).digest("hex").slice(0, 16);
    return { identity: `${identity}#key:${keyId}`, connection, method: "gemini-api-key", apiKey: credential.key };
  }
  if (kind === "external" && credential?.type === "external") {
    for (const { method } of AGY_ACP_AUTH_METHODS) {
      if (method.type === "external" && method.id === credential.methodID) {
        return { identity, connection, method: method.id };
      }
    }
  }
  return yield* Effect.fail(unavailable());
}, Effect.catchDefect(() => Effect.fail(unavailable())));

/** Report to the connection used by the turn, never whichever account is active now. */
export function publishStatus(ctx: Plugin.Context, connection: ResolvedAuth["connection"], failure: string | undefined) {
  if (!connection) return Effect.void;
  return ctx.integration.connection.status({
    integrationID: AGY_ACP_PROVIDER_ID,
    connection,
    status: failure ? { status: "needs_auth", message: failure } : undefined,
  }).pipe(Effect.ignoreCause);
}
