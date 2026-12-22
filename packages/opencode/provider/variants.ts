import type { AcpModelInfo } from "../acp/wire";
import { AGY_ACP_PROVIDER_ID } from "../constants";

const LEVELS = ["low", "medium", "high", "xhigh"] as const;
type Level = { id: (typeof LEVELS)[number]; model: AcpModelInfo };
export type PersistedModel = AcpModelInfo & { hidden?: boolean };
export type CatalogModel = PersistedModel & {
  thinking?: { preferred: Level; levels: Level[] };
};

function syntheticBase(model: PersistedModel, byId: ReadonlyMap<string, PersistedModel>) {
  if (model.hidden) return;
  const split = model.modelId.lastIndexOf("-");
  const base = model.modelId.slice(0, split);
  if (byId.has(base) || !/^(gemini|claude)-/.test(base)) return;
  const suffix = model.modelId.slice(split + 1);
  return LEVELS.some((level) => suffix === level) ? base : undefined;
}

export function catalogModels(models: readonly PersistedModel[]): Map<string, CatalogModel> {
  const byId = new Map(models.map((m) => [m.modelId, m]));
  const catalog = new Map<string, CatalogModel>();
  for (const model of byId.values()) {
    const base = syntheticBase(model, byId);
    if (!base) {
      catalog.set(model.modelId, model);
      continue;
    }
    if (catalog.has(base)) continue;
    const levels: Level[] = [];
    for (const id of LEVELS) {
      const source = byId.get(`${base}-${id}`);
      if (source && !source.hidden) levels.push({ id, model: source });
    }
    const preferred = levels.find((v) => v.id === "high") ?? levels.find((v) => v.id === "medium") ?? levels[0]!;
    const name = preferred.model.name;
    const ending = ` (${preferred.id})`;
    catalog.set(base, {
      modelId: base,
      ...(name === undefined
        ? {}
        : { name: name.toLowerCase().endsWith(ending) ? name.slice(0, -ending.length) : name }),
      thinking: { preferred, levels },
    });
  }
  return catalog;
}

export function resolveWireModel(models: readonly PersistedModel[], id: string, selection: unknown) {
  const model = catalogModels(models).get(id);
  if (selection == null) return { model, wireId: model?.thinking?.preferred.model.modelId ?? id };
  if (!model?.thinking && selection === id) return { model, wireId: id };
  const match = model?.thinking?.levels.find(({ model }) => model.modelId === selection);
  if (!match) throw new Error(`agy model ${selection} is not available for ${id}`);
  return { model, wireId: match.model.modelId };
}

// Before variants, OpenCode's identity block used the concrete name and ID.
function identity(model: AcpModelInfo): string {
  return [
    "# Your Model",
    `- Name: ${model.name ?? model.modelId}`,
    `- Provider ID: ${AGY_ACP_PROVIDER_ID}`,
    `- Model ID: ${model.modelId}`,
  ].join("\n");
}

export function* previousModelSystems(system: string, model: CatalogModel): Generator<string> {
  if (!model.thinking) return;
  const current = identity(model);
  if (!system.includes(current)) return;
  for (const level of model.thinking.levels) {
    yield system.replace(current, () => identity(level.model));
  }
}
