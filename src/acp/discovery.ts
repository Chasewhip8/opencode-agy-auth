import type { Plugin } from "@opencode/plugin/effect";
import { Effect, Fiber, Queue, Semaphore } from "effect";
import { createAgyPluginInstaller } from "./agy-plugin";
import { listAgyModelsEffect, probeAgyEffect } from "./binary";
import { MODELS_STARTUP_WAIT_MS } from "./constants";
import { AgyAcpError, toAgyError } from "./errors";
import type { AgyAuth } from "./live-session";
import { applyAgyAuthEnv, type AcpModelInfo } from "./process";
import { publishStatus, resolveAuth, type ResolvedAuth } from "./register-auth";
import { normalizeModels, registerCatalog, sameModels, type PersistedModel, type PriceSource } from "./register-catalog";
import { CatalogCache } from "./storage";

export interface DiscoveryOptions {
  probe?: typeof probeAgyEffect;
  listModels?: typeof listAgyModelsEffect;
  startupMs?: number;
}

interface Account {
  epoch: number;
  identity: string;
  connection: ResolvedAuth["connection"];
  method: AgyAuth["method"];
  binary: Effect.Effect<{ path: string; install: Effect.Effect<void, Error> }, AgyAcpError>;
  models: readonly PersistedModel[];
  learned: boolean;
  needsAuth: boolean;
}

function priceSource(method?: AgyAuth["method"]): PriceSource {
  if (method === "gemini-api-key") return "google";
  if (method === "agent-platform") return "google-vertex";
  return undefined;
}

/** Only the active account can publish inventory, limits or sign-in status.
 * Serialize state changes, not the CLI lookup: a slow A must never block B. */
export const registerDiscovery = Effect.fn("agy.discovery")(function* (
  ctx: Plugin.Context,
  env: NodeJS.ProcessEnv,
  { probe = probeAgyEffect, listModels = listAgyModelsEffect, startupMs = MODELS_STARTUP_WAIT_MS }: DiscoveryOptions,
) {
  const scope = yield* Effect.scope;
  const gate = yield* Semaphore.make(1);
  const cache = new CatalogCache(ctx.storage);
  let active: Account | undefined;
  let epoch = 0;

  const models = () => active?.models ?? [];
  yield* registerCatalog(ctx, models, () => priceSource(active?.method), () => active?.connection);
  const reload = Effect.gen(function* () {
    yield* ctx.provider.reload();
    yield* ctx.model.reload();
  });

  const commit = Effect.fnUntraced(function* (account: Account, next: readonly PersistedModel[]) {
    if (sameModels(account.models, next)) return;
    account.models = next;
    yield* cache.save(account.identity, next);
    yield* reload;
  });

  const checkBinary = Effect.gen(function* () {
    const result = yield* probe(env);
    if (result.status === "failed") {
      return yield* Effect.fail(new AgyAcpError("other", `agy CLI check failed (${result.path}): ${result.error}`));
    }
    if (result.status !== "ready") return yield* Effect.fail(toAgyError(result));
    const install = yield* createAgyPluginInstaller({ agyPath: result.path, notify: console.info });
    return { path: result.path, install };
  });

  const discover = Effect.fnUntraced(function* (account: Account, auth: ResolvedAuth) {
    const binary = yield* Effect.result(account.binary);
    if (active !== account) return;
    if (binary._tag === "Failure") {
      yield* Effect.logWarning(binary.failure.message);
      // Hide stale entries but retain the cache for a later successful probe.
      return yield* gate.withPermit(Effect.suspend(() => {
        if (account !== active || !account.models.length) return Effect.void;
        account.models = [];
        return reload;
      }));
    }
    const authEnv = applyAgyAuthEnv(env, {
      authMethod: auth.method,
      ...(auth.apiKey !== undefined && { apiKey: auth.apiKey }),
    });
    const result = yield* listModels(binary.success.path, authEnv).pipe(Effect.option);
    if (result._tag === "None" || !result.value.recognized) {
      return yield* Effect.logWarning("agy models unavailable; retaining this account's catalog");
    }
    yield* gate.withPermit(Effect.suspend(() =>
      active === account && !account.learned
        ? commit(account, normalizeModels(result.value.models, account.models))
        : Effect.void,
    ));
  });

  const connect = Effect.fnUntraced(function* (force: boolean) {
    const auth = yield* resolveAuth(ctx).pipe(Effect.tapError(() => Effect.gen(function* () {
      if (!active) return;
      active = undefined;
      yield* reload;
    })));
    if (!force && active?.identity === auth.identity && active.method === auth.method) {
      return { auth: { ...auth, epoch: active.epoch } };
    }

    const previous = active;
    const same = previous?.identity === auth.identity && previous.method === auth.method;
    const cached = same && previous.models.length
      ? previous.models
      : yield* cache.load(auth.identity);
    const account: Account = {
      identity: auth.identity, connection: auth.connection, method: auth.method,
      epoch: ++epoch, models: cached ?? [], learned: false, needsAuth: same && previous.needsAuth,
      binary: yield* Effect.cached(checkBinary),
    };
    active = account;
    if (previous || account.models.length) yield* reload;
    const discovery = yield* Effect.forkIn(discover(account, auth), scope);
    return { auth: { ...auth, epoch: account.epoch }, discovery };
  }, gate.withPermit);

  // Synchronous ACP notifications enter one scoped consumer. Closing the
  // plugin also stops late notifications from warm, handed-over processes.
  const updates = yield* Effect.acquireRelease(Queue.unbounded<Effect.Effect<void>>(), Queue.shutdown);
  yield* Effect.forkScoped(Effect.forever(Queue.take(updates).pipe(Effect.flatMap(gate.withPermit))));
  function update({ epoch }: AgyAuth, apply: (account: Account) => Effect.Effect<void>) {
    Queue.offerUnsafe(updates, Effect.suspend(() => active && active.epoch === epoch ? apply(active) : Effect.void));
  }

  const refresh = connect(true).pipe(
    Effect.catch(() => Effect.logWarning("Could not resolve the active agy connection")),
  );
  const startup = yield* Effect.forkScoped(Effect.gen(function* () {
    const initial = yield* refresh;
    if (initial?.discovery && !models().length) yield* Fiber.join(initial.discovery);
  }));
  yield* Fiber.join(startup).pipe(Effect.timeoutOption(startupMs));

  return {
    models,
    refresh: Effect.asVoid(refresh),
    auth: () => Effect.map(connect(false), ({ auth }) => auth),
    ensurePlugin: Effect.fnUntraced(function* () {
      if (!active) return yield* Effect.fail(new AgyAcpError("other", "No active agy connection"));
      const { path, install } = yield* active.binary;
      yield* install;
      return path;
    }),
    onModels(incoming: AcpModelInfo[], auth: AgyAuth) {
      if (!incoming.length) return;
      update(auth, (account) => {
        account.learned = true;
        return commit(account, normalizeModels(incoming, account.models));
      });
    },
    onContextLimit(modelId: string, size: number, auth: AgyAuth) {
      if (!Number.isSafeInteger(size) || size <= 0) return;
      update(auth, (account) => commit(account, account.models.map((model) =>
        model.modelId === modelId ? { ...model, contextLimit: size } : model,
      )));
    },
    onAuthStatus(failure: string | undefined, auth: AgyAuth) {
      update(auth, (account) => {
        if (!failure && !account.needsAuth) return Effect.void;
        account.needsAuth = Boolean(failure);
        return publishStatus(ctx, account.connection, failure);
      });
    },
  };
});
