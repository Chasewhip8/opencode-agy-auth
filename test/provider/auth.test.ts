import { Integration, type Plugin } from "@opencode/plugin/effect";
import type { IntegrationEditor, IntegrationMethodRegistration } from "@opencode/plugin/effect/integration";
import { Effect } from "effect";
import { describe, expect, it, vi } from "vitest";
import { AGY_ACP_PROVIDER_ID } from "../../packages/opencode/constants";
import { publishStatus, registerIntegration, resolveAuth } from "../../packages/opencode/provider/auth";

const account = { type: "credential", id: "c1", method: "external", label: "Personal" } as const;
type Connections = Plugin.Context["integration"]["connection"];

function context(connection: Connections) {
  return { integration: { connection } } as Plugin.Context;
}

describe("OpenCode integration", () => {
  it("offers external Google logins and Vertex ADC, and only stores an API key through OpenCode", () => {
    const methods: IntegrationMethodRegistration[] = [];
    const integration = { id: AGY_ACP_PROVIDER_ID, name: "" };
    const editor: IntegrationEditor = {
      list: () => [],
      get: () => undefined,
      update(id, apply) {
        expect(id).toBe(integration.id);
        apply(integration);
      },
      remove: vi.fn(),
      method: { list: () => [], update: (registration) => methods.push(registration), remove: vi.fn() },
    };
    const transform: Plugin.Context["integration"]["transform"] = (apply) =>
      Effect.sync(() => {
        apply(editor);
        return { dispose: Effect.void };
      });
    const ctx = { integration: { transform } } as Plugin.Context;
    Effect.runSync(Effect.scoped(registerIntegration(ctx)));
    expect(integration.name).toBe("Antigravity CLI (ACP)");
    expect(methods.every(({ integrationID }) => integrationID === integration.id)).toBe(true);
    const login = [{ type: "boolean", default: true, description: expect.stringContaining("agy login") }];
    expect(methods.map(({ method }) => method)).toMatchObject([
      { type: "external", id: "oauth-personal", form: login },
      { type: "external", id: "oauth-business", form: login },
      { type: "key", label: "Gemini API key" },
      {
        type: "external",
        id: "agent-platform",
        form: [{ description: expect.stringContaining("gcloud auth application-default login") }],
      },
    ]);
  });

  it.each(["oauth-personal", "oauth-business", "agent-platform"])("resolves %s without reading tokens", (id) => {
    const ctx = context({
      active: () => Effect.succeed(account),
      resolve: () => Effect.succeed({ type: "external", methodID: Integration.MethodID.make(id) }),
      status: vi.fn(),
    });
    expect(Effect.runSync(resolveAuth(ctx))).toStrictEqual({
      identity: "credential:c1",
      connection: account,
      method: id,
    });
  });

  it("keeps connection-scoped cache keys stable and isolates a replacement key on the same account", () => {
    const connection = { ...account, method: "key" } as const;
    let key = "test-key";
    const ctx = context({
      active: () => Effect.succeed(connection),
      resolve: () => Effect.succeed({ type: "key", key }),
      status: vi.fn(),
    });
    const read = resolveAuth(ctx);
    const first = Effect.runSync(read);
    expect(first).toEqual({
      identity: "credential:c1#key:62af8704764faf8e",
      connection,
      method: "gemini-api-key",
      apiKey: key,
    });
    key = "replacement";
    expect(Effect.runSync(read).identity).not.toBe(first.identity);
  });

  it("keys environment connections by name, not the environment value", () => {
    const connection = { type: "env", name: "GEMINI_API_KEY" } as const;
    const ctx = context({
      active: () => Effect.succeed(connection),
      resolve: () => Effect.succeed({ type: "key", key: "test-key" }),
      status: vi.fn(),
    });
    expect(Effect.runSync(resolveAuth(ctx)).identity).toBe("env:GEMINI_API_KEY#key:62af8704764faf8e");
  });

  it("uses the local login only when explicitly disconnected", () => {
    const local = { identity: "none", connection: undefined, method: "oauth-personal" };
    const resolve = vi.fn(() => Effect.fail("unavailable"));
    const status = vi.fn();
    const disconnected = context({ active: () => Effect.succeed(undefined), resolve, status });
    expect(Effect.runSync(resolveAuth(disconnected))).toStrictEqual(local);
    expect(resolve).not.toHaveBeenCalled();
  });

  it.each([
    ["active lookup defect", Effect.die("internal"), Effect.succeed(undefined)],
    ["resolve error", Effect.succeed(account), Effect.fail("internal")],
    ["missing credential", Effect.succeed(account), Effect.succeed(undefined)],
    ["unexpected key", Effect.succeed(account), Effect.succeed({ type: "key", key: "internal" } as const)],
    [
      "empty key",
      Effect.succeed({ ...account, method: "key" } as const),
      Effect.succeed({ type: "key", key: "  " } as const),
    ],
    [
      "unknown login",
      Effect.succeed(account),
      Effect.succeed({ type: "external", methodID: Integration.MethodID.make("other") } as const),
    ],
  ] as const)("rejects %s without switching to local credentials or leaking details", (_, active, credential) => {
    const ctx = context({ active: () => active, resolve: () => credential, status: vi.fn() });
    const error = Effect.runSync(Effect.flip(resolveAuth(ctx)));
    expect(error.message).toContain("Reconnect google-agy-acp");
    expect(error.message).not.toContain("internal");
  });

  it("reports and clears needs_auth on the originating connection, not the new active account", () => {
    const calls: Parameters<Connections["status"]>[0][] = [];
    const ctx = context({
      active: () => Effect.succeed({ ...account, id: "new" }),
      resolve: vi.fn(),
      status: (input) =>
        Effect.sync(() => {
          calls.push(input);
        }),
    });
    const failure = { status: "needs_auth", message: "Sign in" } as const;
    Effect.runSync(publishStatus(ctx, account, failure.message));
    Effect.runSync(publishStatus(ctx, account, undefined));
    Effect.runSync(publishStatus(ctx, undefined, failure.message));
    expect(calls).toStrictEqual([
      { integrationID: AGY_ACP_PROVIDER_ID, connection: account, status: failure },
      { integrationID: AGY_ACP_PROVIDER_ID, connection: account, status: undefined },
    ]);
  });

  it("does not fail a turn when the host cannot display connection status", () => {
    const ctx = context({ active: vi.fn(), resolve: vi.fn(), status: () => Effect.die("display unavailable") });
    Effect.runSync(publishStatus(ctx, account, "Sign in"));
  });
});
