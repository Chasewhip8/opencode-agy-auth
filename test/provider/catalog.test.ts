import { existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { Model, type Plugin, Provider } from "@opencode/plugin/effect";
import type { ProviderEditor, ProviderRecord } from "@opencode/plugin/effect/provider";
import { Effect, Schema, type Types } from "effect";
import { describe, expect, it, vi } from "vitest";
import { AGY_ACP_PROVIDER_ID } from "../../packages/opencode/constants";
import type { ResolvedAuth } from "../../packages/opencode/provider/auth";
import {
  DEFAULT_CONTEXT_LIMIT,
  normalizeModels,
  registerCatalog,
  sameModels,
} from "../../packages/opencode/provider/catalog";
import { createGoogleAgyAcp } from "../../packages/opencode/provider/sdk-placeholder";
import type { PersistedModel } from "../../packages/opencode/provider/variants";

const id = Provider.ID.make(AGY_ACP_PROVIDER_ID);
const zeroCost = [{ input: 0, output: 0, cache: { read: 0, write: 0 } }];

describe("discovery snapshots", () => {
  const first = [
    { modelId: "m1", name: "One" },
    { modelId: "m2", contextLimit: 500_000 },
  ];

  it("ignores order and duplicate IDs, but detects renames, limits and retirements", () => {
    const incoming = [{ modelId: "m2" }, { modelId: "m1", name: "One" }, { modelId: "m1", name: "Duplicate" }];
    const next = normalizeModels(incoming, first);
    expect(sameModels(first, next)).toBe(true);
    incoming[1]!.name = "Renamed";
    expect(sameModels(first, next)).toBe(true);
    expect(sameModels(first, normalizeModels(incoming, first))).toBe(false);
    expect(sameModels(first, normalizeModels([{ modelId: "m1", name: "One" }], first))).toBe(false);
    expect(sameModels(first, normalizeModels([...first, { modelId: "m2", contextLimit: 900 }], first))).toBe(false);
    expect(sameModels(first, [])).toBe(false);
    expect(sameModels(first, [first[0]!, first[0]!])).toBe(false);
  });

  it("retains learned limits across retirement and reappearance, but not after clearing the account", () => {
    const next = normalizeModels([{ modelId: "m3" }], first);
    expect(next).toEqual([
      { modelId: "m3" },
      { modelId: "m1", name: "One", hidden: true },
      { modelId: "m2", contextLimit: 500_000, hidden: true },
    ]);
    expect(normalizeModels([{ modelId: "m2" }], next)[0]).toStrictEqual({ modelId: "m2", contextLimit: 500_000 });
    expect(next[2]?.hidden).toBe(true);
    const cleared = normalizeModels([], next);
    expect(cleared).toEqual([]);
    expect(normalizeModels([{ modelId: "m2" }], cleared)).toStrictEqual([{ modelId: "m2" }]);
  });

  it.each([0, -1, 1.5, Infinity, NaN, 1e30])("ignores invalid discovered limits (%s)", (contextLimit) => {
    expect(
      normalizeModels(
        [
          { modelId: "m1", contextLimit },
          { modelId: "m2", contextLimit },
        ],
        first,
      ),
    ).toStrictEqual([{ modelId: "m1" }, { modelId: "m2", contextLimit: 500_000 }]);
  });
});

function render(
  models: readonly PersistedModel[],
  options: {
    existing?: ProviderRecord;
    method?: ResolvedAuth["method"];
    upstream?: ProviderRecord;
    connection?: ProviderRecord["sourceConnection"];
  } = {},
) {
  let provider: Provider.Info | undefined;
  let sourceConnection: ProviderRecord["sourceConnection"];
  const definitions = new Map<string, Model.Info>();
  const editor: ProviderEditor = {
    list: vi.fn(),
    get: (key) =>
      key === id ? options.existing : key === options.upstream?.provider.id ? options.upstream : undefined,
    add: (definition) => {
      provider = Provider.Info.make(definition.info);
      sourceConnection = definition.sourceConnection;
      for (const model of definition.models) definitions.set(model.id, model);
    },
    update: vi.fn(),
    remove: vi.fn(),
    models: {
      set: vi.fn(),
      remove: vi.fn(),
      update(pid, mid, apply) {
        expect(pid).toBe(provider?.id);
        const current = definitions.get(mid) ?? Model.Info.default(id, Model.ID.make(mid));
        const draft = structuredClone(current) as Types.DeepMutable<Model.Info>;
        apply(draft);
        definitions.set(mid, Model.Info.make(draft));
      },
    },
  };
  const transform: Plugin.Context["provider"]["transform"] = (apply) =>
    Effect.sync(() => {
      apply(editor);
      return { dispose: Effect.void };
    });
  const ctx = { provider: { transform } } as Plugin.Context;
  const register = registerCatalog(ctx, () => ({
    models,
    method: options.method ?? "oauth-personal",
    connection: options.connection,
  }));
  Effect.runSync(Effect.scoped(register));
  return { provider: provider!, models: definitions, ...(sourceConnection && { sourceConnection }) };
}

describe("OpenCode provider transform", () => {
  it("registers the auto provider even before discovery, with cache warming off and a local placeholder", () => {
    const result = render([]);
    expect(result.provider).toMatchObject({
      id,
      name: "Antigravity CLI (ACP)",
      activation: "auto",
      integrationID: id,
      settings: { cache: { warming: false } },
    });
    expect(result).not.toHaveProperty("sourceConnection");
    expect(result.models.size).toBe(0);
    expect(result.provider.package).toMatch(/^aisdk:file:.*\/sdk-placeholder\.(js|ts)$/);
    expect(existsSync(fileURLToPath(result.provider.package.slice("aisdk:".length)))).toBe(true);
    expect(() => createGoogleAgyAcp().languageModel("m1")).toThrow(/OpenCode v2.6.6/);
  });

  it("preserves a disabled provider, custom cache policy and other provider settings", () => {
    const settings = { timeout: 60_000, cache: { ttl: "5m", warming: { interval: "3m" } } } as const;
    const provider = { ...Provider.Info.empty(id), activation: "disabled", settings } as const;
    const result = render([], { existing: { provider, models: new Map() } });
    expect(result.provider.activation).toBe("disabled");
    expect(result.provider.settings).toEqual(settings);
  });

  it.each(["key", "external"] as const)("binds the discovered inventory to its %s connection", (method) => {
    const connection = { type: "credential", id: "c1", label: "account", method } as const;
    const result = render([{ modelId: "gemini-2.5-pro" }], { connection });
    expect(result.sourceConnection).toEqual(connection);
    expect(result.models.get("gemini-2.5-pro")?.status).toBe("active");
    expect(result.provider.activation).toBe("auto");
  });

  it("never republishes an earlier account's inventory on a different connection", () => {
    const first = { type: "credential", id: "c1", label: "personal", method: "external" } as const;
    const previous = render([{ modelId: "gemini-pro-high" }], { connection: first });
    const connection = { ...first, id: "c2", label: "business" };
    const next = render([{ modelId: "gemini-flash-low" }], { existing: previous, connection });
    expect(next.sourceConnection).toEqual(connection);
    expect([...next.models.keys()]).toEqual(["gemini-flash"]);
  });

  it("does not require a connection to populate source records, but leaves activation to OpenCode", () => {
    const result = render([{ modelId: "gpt-one" }, { modelId: "retired", hidden: true, contextLimit: 400_000 }]);
    expect(result).not.toHaveProperty("sourceConnection");
    expect(result.provider.activation).toBe("auto");
    expect(DEFAULT_CONTEXT_LIMIT).toEqual(1_048_576);
    expect(result.models.get("gpt-one")).toMatchObject({
      providerID: id,
      id: "gpt-one",
      modelID: "gpt-one",
      family: "gpt",
      name: "gpt-one",
      status: "active",
      enabled: true,
      capabilities: {
        tools: true,
        temperature: false,
        input: ["text", "image", "audio", "video", "pdf"],
        output: ["text"],
      },
      limit: { context: DEFAULT_CONTEXT_LIMIT, output: 65_536 },
      cost: zeroCost,
      variants: [],
    });
    expect(result.models.get("retired")).toMatchObject({
      status: "deprecated",
      enabled: true,
      family: "unknown",
      limit: { context: 400_000, output: 65_536 },
    });
  });

  it("publishes only active variants with concrete wire IDs and the smallest applicable context window", () => {
    const result = render([
      { modelId: "claude-opus-high", name: "Claude Opus (High)", contextLimit: 900_000 },
      { modelId: "claude-opus-xhigh", contextLimit: 20_000, hidden: true },
      { modelId: "claude-opus-low", contextLimit: 400_000 },
    ]);
    expect([...result.models.keys()]).toEqual(["claude-opus", "claude-opus-xhigh"]);
    expect(result.models.get("claude-opus")).toMatchObject({
      id: "claude-opus",
      modelID: "claude-opus",
      family: "claude",
      name: "Claude Opus",
      settings: { agyModelId: "claude-opus-high" },
      experimental: { defaultVariant: "high" },
      variants: [
        { id: "low", settings: { agyModelId: "claude-opus-low" } },
        { id: "high", settings: { agyModelId: "claude-opus-high" } },
      ],
      limit: { context: 400_000, output: 65_536 },
      cost: zeroCost,
    });
    expect(result.models.get("claude-opus-xhigh")).toMatchObject({ status: "deprecated", variants: [] });
  });

  it("replaces a stale default and clears variant routing when a real base model appears", () => {
    const high = render([{ modelId: "gemini-neon-high" }]);
    const medium = render([{ modelId: "gemini-neon-medium" }], { existing: high });
    const grouped = medium.models.get("gemini-neon")!;
    expect(grouped).toMatchObject({
      settings: { agyModelId: "gemini-neon-medium" },
      experimental: { defaultVariant: "medium" },
      variants: [{ id: "medium", settings: { agyModelId: "gemini-neon-medium" } }],
    });
    medium.models.set(grouped.id, { ...grouped, settings: { ...grouped.settings, custom: 42 } });
    const base = render([{ modelId: "gemini-neon" }, { modelId: "gemini-neon-low" }], { existing: medium });
    const plain = base.models.get("gemini-neon")!;
    expect(plain.variants).toEqual([]);
    expect(plain.settings).toEqual({ custom: 42 });
    expect(plain.experimental).not.toHaveProperty("defaultVariant");
  });

  const billing = [
    ["gemini-api-key", "google"],
    ["agent-platform", "google-vertex"],
  ] as const;
  it.each(billing)("uses %s pricing from %s but never charges OAuth", (method, source) => {
    const provider = Provider.Info.empty(Provider.ID.make(source));
    const model = Model.Info.default(provider.id, Model.ID.make("gemini-pro"));
    const cost = Schema.decodeUnknownSync(Schema.Array(Model.Cost))([
      { input: 1.25, output: 10, cache: { read: 0.31, write: 0 } },
      { tier: { type: "context", size: 128_000 }, input: 2, output: 12, cache: { read: 0.5, write: 0 } },
    ]);
    const upstream = { provider, models: new Map([[model.id, { ...model, cost }]]) };
    const models = [{ modelId: "gemini-pro-high" }, { modelId: "missing" }];
    const billed = render(models, { method, upstream });
    const actual = billed.models.get("gemini-pro")!.cost;
    expect(actual).toEqual(cost);
    expect(actual[0]!.cache).not.toBe(cost[0]!.cache);
    expect(actual[1]!.tier).not.toBe(cost[1]!.tier);
    expect(billed.models.get("missing")?.cost).toEqual(zeroCost);
    expect(render(models, { upstream, existing: billed }).models.get("gemini-pro")?.cost).toEqual(zeroCost);

    const concrete = Model.Info.default(provider.id, Model.ID.make("gemini-pro-high"));
    const byWireId = { provider, models: new Map([[concrete.id, { ...concrete, cost }]]) };
    expect(render(models, { method, upstream: byWireId }).models.get("gemini-pro")?.cost).toEqual(cost);
  });
});
