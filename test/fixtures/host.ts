import type { Plugin } from "@opencode/plugin/effect";
import { Effect, Exit, Queue, Scope, Stream } from "effect";
import { ProcessPoolRegistry } from "../../packages/opencode/acp/pool";
import { AGY_ACP_PROVIDER_ID } from "../../packages/opencode/constants";
import type { AgyLanguageModel } from "../../packages/opencode/model/language-model";
import { type RegistrationOptions, registerProvider } from "../../packages/opencode/provider/register";
import type { LiveSession } from "../../packages/opencode/session/live";
import { memoryStorage } from "./session-store";

type Hook = (input: unknown) => Effect.Effect<void>;
type Login = { id: string; value: { type: "external"; methodID: string } | { type: "key"; key: string } };
type Info = { location: { directory: string }; fork?: { sessionID: string }; parentID?: string };

export function host(directory = process.cwd()) {
  const { map, storage } = memoryStorage({ "migrations/sessions.json": true });
  const scope = Scope.makeUnsafe();
  const events = Effect.runSync(Queue.unbounded<unknown>());
  const location = { directory, workspaceID: undefined as string | undefined };
  const hooks = new Map<string, { run: Hook; providerID?: string }>();
  const sessions = new Map<string, Info>();
  const statuses: unknown[] = [];
  const reloads: string[] = [];
  let login: Login | undefined;
  let transform: ((editor: unknown) => void) | undefined;

  function register(acquire: () => void, release: () => void) {
    const dispose = Effect.sync(release);
    return Effect.acquireRelease(
      Effect.sync(() => {
        acquire();
        return { dispose };
      }),
      () => dispose,
    );
  }
  const hook = (name: string, run: Hook, options?: { providerID: string }) =>
    register(
      () => hooks.set(name, { run, ...options }),
      () => hooks.delete(name),
    );
  const ctx = {
    storage,
    location,
    event: { subscribe: () => Stream.fromQueue(events) },
    session: {
      hook,
      get: ({ sessionID }: { sessionID: string }) => {
        const info = sessions.get(sessionID);
        return info ? Effect.succeed(info) : Effect.fail(new Error("session not found"));
      },
    },
    aisdk: { hook },
    integration: {
      transform: () => Effect.succeed({ dispose: Effect.void }),
      connection: {
        active: () => Effect.sync(() => login && { id: login.id, type: "credential", method: login.value.type }),
        resolve: () => Effect.sync(() => login?.value),
        status: (input: unknown) => Effect.sync(() => statuses.push(input)),
      },
    },
    provider: {
      transform: (fn: typeof transform) =>
        register(
          () => {
            transform = fn;
          },
          () => {
            transform = undefined;
          },
        ),
      reload: () => Effect.sync(() => reloads.push("provider")),
    },
    model: { reload: () => Effect.sync(() => reloads.push("model")) },
  } as unknown as Plugin.Context;
  async function call<T>(name: string, input: T, providerID = AGY_ACP_PROVIDER_ID) {
    const handler = hooks.get(name);
    if (!handler) throw new Error(`Hook ${name} was not registered`);
    if (!handler.providerID || handler.providerID === providerID) await Effect.runPromise(handler.run(input));
    return input;
  }
  const run = <A>(effect: Effect.Effect<A, never, Scope.Scope>) => Effect.runPromise(Scope.provide(effect, scope));
  const poolRegistry = new ProcessPoolRegistry<LiveSession>(0);
  return {
    ctx,
    map,
    sessions,
    statuses,
    location,
    hooks,
    reloads,
    call,
    run,
    poolRegistry,
    connect(next: Login | undefined) {
      login = next;
    },
    event(type: string, data: unknown = {}, location?: object) {
      Queue.offerUnsafe(events, { type, data, location });
    },
    catalog() {
      const models = new Map<string, Record<string, unknown>>();
      let connection: unknown;
      transform?.({
        get: () => undefined,
        add: ({ sourceConnection }: { sourceConnection: unknown }) => {
          connection = sourceConnection;
        },
        models: {
          update(_: string, id: string, apply: (draft: object) => void) {
            const draft = {};
            apply(draft);
            models.set(id, draft);
          },
        },
      });
      return { models, connection };
    },
    async model(id: string, agyModelId?: string, options: Record<string, unknown> = {}) {
      const event = {
        model: { providerID: AGY_ACP_PROVIDER_ID, settings: { agyModelId } },
        options,
        sdk: undefined as { languageModel(id: string): AgyLanguageModel } | undefined,
      };
      await call("sdk", event);
      return event.sdk!.languageModel(id);
    },
    async start(options: RegistrationOptions = {}) {
      const deps = await run(registerProvider(ctx, { poolRegistry, ...options }));
      if (!deps) throw new Error("No local provider");
      return deps;
    },
    close: () => Effect.runPromise(Scope.close(scope, Exit.void)),
  };
}
