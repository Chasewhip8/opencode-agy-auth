import type { Plugin } from "@opencode/plugin/effect";
import { Effect } from "effect";
import { AGY_ACP_PROVIDER_ID } from "./constants";
import { registerDiscovery, type DiscoveryOptions } from "./discovery";
import { AgyAcpLanguageModel, type AgyAcpDeps, type LiveSession } from "./language-model";
import { resolveWireModel } from "./model-variants";
import { AgyProcessPoolRegistry } from "./process";
import { registerIntegration } from "./register-auth";
import { registerSessionHooks, sessionInfo } from "./session-hooks";
import { migrateSessions, StorageSessionStore } from "./storage";
import { resolveSoftTimeoutMs } from "./tool-timeout";

const sharedPools = new AgyProcessPoolRegistry<LiveSession>();

export interface RegistrationOptions extends DiscoveryOptions {
  env?: NodeJS.ProcessEnv;
  poolRegistry?: AgyProcessPoolRegistry<LiveSession>;
}

export const registerAgyAcpProvider = Effect.fn("agy.register")(function* (
  ctx: Plugin.Context,
  options: RegistrationOptions = {},
) {
  if (ctx.location.workspaceID) return;
  const env = options.env ?? process.env;
  const owner = yield* Effect.acquireRelease(
    Effect.sync(() => (options.poolRegistry ?? sharedPools).attach()),
    (owner) => Effect.tryPromise(() => owner.detach()).pipe(Effect.ignore),
  );

  yield* registerIntegration(ctx);
  yield* migrateSessions(ctx.storage);
  const discovery = yield* registerDiscovery(ctx, env, options);
  const deps: AgyAcpDeps = {
    pool: owner.pool,
    store: new StorageSessionStore(ctx.storage),
    cwd: ctx.location.directory,
    resolveCwd: (id) => Effect.map(sessionInfo(ctx, id), (info) => info?.location.directory),
    env,
    auth: discovery.auth,
    ensurePlugin: discovery.ensurePlugin,
    onModels: discovery.onModels,
    onAuthStatus: discovery.onAuthStatus,
    onContextLimit: discovery.onContextLimit,
    log: (level, message) => console[level](`[agy] ${message}`),
  };

  yield* ctx.aisdk.hook("sdk", (event) => Effect.sync(() => {
    // The SDK can outlive the catalog that created it.
    const selected = event.model.settings?.agyModelId;
    const softTimeoutMs = resolveSoftTimeoutMs(event.options, env);
    event.sdk = {
      languageModel(id: string) {
        const { model, wireId } = resolveWireModel(discovery.models(), id, selected);
        return new AgyAcpLanguageModel(wireId, { ...deps, softTimeoutMs }, model);
      },
    };
  }), { providerID: AGY_ACP_PROVIDER_ID });

  yield* registerSessionHooks(ctx, deps, discovery.refresh, () => owner.detach("shutdown"));
  return deps;
});
