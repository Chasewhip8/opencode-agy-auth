import { AGY_ACP_PROVIDER_ID } from "./constants";
import type { AcpModelInfo } from "./process";

const LEVELS = ["low", "medium", "high", "xhigh"];
type Level = { id: string; model: AcpModelInfo };
export type PersistedModel = AcpModelInfo & { hidden?: boolean };
export type CatalogModel = PersistedModel & {
  thinking?: { preferred: Level; levels: Level[] };
};

// Discovery, learned limits and ACP sessions all use the concrete IDs. Only
// the OpenCode catalog groups them, even if the account has just one level.
export function catalogModels(models: readonly PersistedModel[]): Map<string, CatalogModel> {
  const byId = new Map(models.map((m) => [m.modelId, m]));
  const catalog = new Map<string, CatalogModel>();
  for (const model of byId.values()) {
    const split = model.modelId.lastIndexOf("-");
    const base = model.modelId.slice(0, split);
    const suffix = model.modelId.slice(split + 1);
    // Keep retired IDs addressable as deprecated models, never as available
    // levels. Even a retired real base ID takes precedence over a synthetic one.
    if (model.hidden || !/^(gemini|claude)-/.test(base) || !LEVELS.includes(suffix) || byId.has(base)) {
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
      ...(name === undefined ? {} : { name: name.toLowerCase().endsWith(ending) ? name.slice(0, -ending.length) : name }),
      thinking: { preferred, levels },
    });
  }
  return catalog;
}

// OpenCode's opencode.prompt.identity inserts this exact block in the system
// prompt. A pre-variant session used its concrete model's name and ID.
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
