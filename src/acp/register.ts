import type { Plugin } from "@opencode/plugin/effect";
import { Effect } from "effect";
import { AGY_ACP_PROVIDER_ID } from "./constants";
import { registerDiscovery, type DiscoveryOptions } from "./discovery";
import { AgyAcpLanguageModel, type AgyAcpDeps, type LiveSession } from "./language-model";
import { catalogModels } from "./model-variants";
import { AgyProcessPoolRegistry } from "./process";
import { registerIntegration } from "./register-auth";
import { registerSessionHooks, sessionInfo } from "./session-hooks";
import { migrateSessions, StorageSessionStore } from "./storage";
import { resolveSoftTimeoutMs } from "./tool-timeout";

// Location instances share warm processes. The last owner gives a replacement
// plugin a short handover window, unless OpenCode is shutting down.
const pools = new AgyProcessPoolRegistry<LiveSession>();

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
    Effect.sync(() => (options.poolRegistry ?? pools).attach()),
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
    // OpenCode merges variant settings before caching the SDK. Resolve the
    // concrete model at use time, against the current account's inventory.
    const selected = event.model.settings?.agyModelId;
    const timeout = resolveSoftTimeoutMs(event.options, env);
    event.sdk = {
      languageModel(id: string) {
        const model = catalogModels(discovery.models()).get(id);
        const wireId = selected ?? model?.thinking?.preferred.model.modelId ?? id;
        if (typeof wireId !== "string" || (wireId !== id || model?.thinking) &&
          !model?.thinking?.levels.some((level) => level.model.modelId === wireId)) {
          throw new Error(`agy model ${wireId} is not available for ${id}`);
        }
        return new AgyAcpLanguageModel(wireId, { ...deps, softTimeoutMs: timeout.ms }, model);
      },
    };
  }), { providerID: AGY_ACP_PROVIDER_ID });

  yield* registerSessionHooks(ctx, deps, discovery.refresh, () => owner.detach(true));
  return deps;
});
