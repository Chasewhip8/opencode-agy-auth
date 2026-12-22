import { existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { Integration, Model, type Plugin, Provider } from "@opencode/plugin/effect";
import { Effect, type Types } from "effect";
import { AGY_ACP_PROVIDER_ID } from "./constants";
import { catalogModels, type CatalogModel, type PersistedModel } from "./model-variants";
import type { AcpModelInfo } from "./process";
import type { ResolvedAuth } from "./register-auth";

export const AGY_ACP_PROVIDER_NAME = "Antigravity CLI (ACP)";
export const DEFAULT_CONTEXT_LIMIT = 1_048_576;
export type { PersistedModel } from "./model-variants";
export type PriceSource = "google" | "google-vertex" | undefined;

/** The bundled placeholder sits beside dist/index.js; source checkouts use the .ts sibling. */
export function placeholderPackage(base: string = import.meta.url): string {
  const js = new URL("./sdk-placeholder.js", base);
  const url = existsSync(fileURLToPath(js)) ? js : new URL("./sdk-placeholder.ts", base);
  return `aisdk:${url.href}`;
}

// `agy models` and session/new can list the same inventory in different orders.
export function sameModels(a: readonly PersistedModel[], b: readonly PersistedModel[]): boolean {
  if (a.length !== b.length) return false;
  const byId = new Map(a.map((m) => [m.modelId, m]));
  return b.every((m) => {
    const existing = byId.get(m.modelId);
    byId.delete(m.modelId);
    return (
      existing !== undefined &&
      existing.name === m.name &&
      existing.contextLimit === m.contextLimit &&
      Boolean(existing.hidden) === Boolean(m.hidden)
    );
  });
}

/** A non-empty discovery retires omitted models for this account. An empty list clears the inventory. */
export function normalizeModels(
  incoming: readonly AcpModelInfo[],
  previous: readonly PersistedModel[],
): PersistedModel[] {
  if (!incoming.length) return [];
  const limits = new Map<string, number>();
  for (const { modelId, contextLimit } of [...previous, ...incoming]) {
    if (contextLimit !== undefined && Number.isSafeInteger(contextLimit) && contextLimit > 0) {
      limits.set(modelId, contextLimit);
    }
  }
  const models = new Map<string, PersistedModel>();
  function add({ modelId, name }: AcpModelInfo, hidden: boolean) {
    if (!modelId || models.has(modelId)) return;
    const contextLimit = limits.get(modelId);
    models.set(modelId, {
      modelId,
      ...(name === undefined ? {} : { name }),
      ...(contextLimit === undefined ? {} : { contextLimit }),
      ...(hidden ? { hidden: true } : {}),
    });
  }
  for (const model of incoming) add(model, false);
  for (const model of previous) add(model, true);
  return [...models.values()];
}

function family(id: string): string {
  if (id.startsWith("gemini")) return "gemini";
  if (id.startsWith("claude")) return "claude";
  if (id.startsWith("gpt")) return "gpt";
  return "unknown";
}

function applyModel(
  draft: Types.DeepMutable<Model.Info>,
  model: CatalogModel,
  cost: readonly Model.Cost[] | undefined,
) {
  draft.modelID = Model.ID.make(model.modelId);
  draft.name = model.name ?? model.modelId;
  draft.family = Model.Family.make(family(model.modelId));
  draft.capabilities = {
    tools: true,
    temperature: false,
    input: ["text", "image", "audio", "video", "pdf"],
    output: ["text"],
  };
  draft.status = model.hidden ? "deprecated" : "active";
  draft.enabled = true;
  const zero = Model.Cost.fields.input.zero;
  draft.cost = cost?.length
    ? structuredClone([...cost])
    : [{ input: zero, output: zero, cache: { read: zero, write: zero } }];
  draft.limit = { context: model.contextLimit ?? DEFAULT_CONTEXT_LIMIT, output: 65_536 };
  draft.variants = [];
  if (!model.thinking) {
    if (draft.settings) delete draft.settings.agyModelId;
    if (draft.experimental) delete draft.experimental.defaultVariant;
    return;
  }

  const { levels, preferred } = model.thinking;
  // OpenCode has one limit per model. The picker hint alone doesn't route
  // unqualified requests, so the model also needs the preferred wire ID.
  draft.limit.context = Math.min(...levels.map(({ model }) => model.contextLimit ?? DEFAULT_CONTEXT_LIMIT));
  draft.variants = levels.map(({ id, model }) => ({
    id: Model.VariantID.make(id),
    settings: { agyModelId: model.modelId },
  }));
  draft.experimental = { ...draft.experimental, defaultVariant: Model.VariantID.make(preferred.id) };
  draft.settings = { ...draft.settings, agyModelId: preferred.model.modelId };
}

/** Publish source definitions before OpenCode applies model transforms such as Claude context caps. */
export const registerCatalog = Effect.fn("agy.registerCatalog")(function* (
  ctx: Plugin.Context,
  models: () => readonly PersistedModel[],
  priceSource: () => PriceSource,
  connection?: () => ResolvedAuth["connection"],
) {
  const pkg = placeholderPackage();
  const id = Provider.ID.make(AGY_ACP_PROVIDER_ID);
  yield* ctx.provider.transform((editor) => {
    const existing = editor.get(id);
    const provider = existing?.provider ?? Provider.Info.empty(id);
    const cache = provider.settings?.cache;
    const catalog = catalogModels(models());
    const sourceConnection = connection?.();
    editor.add({
      info: {
        ...provider,
        name: AGY_ACP_PROVIDER_NAME,
        package: pkg,
        integrationID: Integration.ID.make(id),
        // agy embeds a per-session Conversation ID, so warming a throwaway fork misses the cache.
        settings: { ...provider.settings, cache: { ...cache, warming: cache?.warming ?? false } },
      },
      // Preserve customizations on current IDs, not another account's inventory.
      models: existing ? [...existing.models.values()].filter((model) => catalog.has(model.id)) : [],
      ...(sourceConnection && { sourceConnection }),
    });
    const source = priceSource();
    const upstream = source ? editor.get(source)?.models : undefined;
    for (const model of catalog.values()) {
      let cost = upstream?.get(model.modelId)?.cost;
      if (!cost?.length && model.thinking) cost = upstream?.get(model.thinking.preferred.model.modelId)?.cost;
      editor.models.update(id, model.modelId, (draft) => applyModel(draft, model, cost));
    }
  });
});
