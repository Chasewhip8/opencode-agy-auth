import type { AcpSessionUpdate, AcpUsage } from "../acp/wire";
import { PROMPT_CACHE_TTL_MS } from "../constants";
import { mapUsage } from "../model/stream";

type UsageUpdate = Extract<AcpSessionUpdate, { sessionUpdate: "usage_update" }>;
const fields = ["inputTokens", "cachedReadTokens", "cachedWriteTokens", "outputTokens", "thoughtTokens"] as const;

export function contextLimit(update: AcpSessionUpdate) {
  if (update.sessionUpdate === "usage_update" && Number.isFinite(update.size) && update.size > 0) return update.size;
  return undefined;
}

/** agy before 1.5.30 reports context use but no cumulative turnUsage. */
export class SessionUsage {
  private last: { used: number; at: number } | undefined;

  constructor(private readonly now: () => number = Date.now) {}

  reset() {
    this.last = undefined;
  }

  remember(used: number | undefined) {
    if (used !== undefined && used > 0) this.last = { used, at: this.now() };
  }

  estimate(used: number): AcpUsage {
    const now = this.now();
    const previous = this.last && now - this.last.at <= PROMPT_CACHE_TTL_MS ? this.last.used : 0;
    const cached = Math.min(previous, used);
    this.last = { used, at: now };
    return { inputTokens: used - cached, ...(cached > 0 && { cachedReadTokens: cached }) };
  }
}

/** PromptResult.usage includes rounds already counted at tool pauses. */
export class TurnUsage {
  private readonly emitted: AcpUsage = {};
  private pending: AcpUsage | undefined;
  private pendingUsed: number | undefined;
  contextUsed: number | undefined;

  observe(update: UsageUpdate) {
    if (Number.isFinite(update.used)) {
      this.contextUsed = update.used;
      if (update.used > 0) this.pendingUsed = update.used;
    }
    const totals = update._meta?.antigravity?.turnUsage;
    if (!totals) return;
    const usage: AcpUsage = {};
    for (const key of fields) {
      const value = totals[key];
      if (value !== undefined && Number.isFinite(value) && value >= 0) usage[key] = value;
    }
    if (Object.values(usage).some((n) => n > 0)) this.pending = usage;
  }

  private remaining(totals: AcpUsage) {
    const delta: AcpUsage = {};
    for (const key of fields) {
      const value = totals[key];
      if (value !== undefined) delta[key] = Math.max(0, value - (this.emitted[key] ?? 0));
    }
    return delta;
  }

  pause(session: SessionUsage) {
    const { pending, pendingUsed } = this;
    this.pending = undefined;
    this.pendingUsed = undefined;
    let delta: AcpUsage;
    if (pending) {
      session.remember(this.contextUsed);
      delta = this.remaining(pending);
    } else if (pendingUsed !== undefined) {
      delta = session.estimate(pendingUsed);
    } else return mapUsage();
    for (const key of fields) {
      const value = delta[key];
      if (value !== undefined) this.emitted[key] = (this.emitted[key] ?? 0) + value;
    }
    return mapUsage(delta);
  }

  finish(totals?: AcpUsage) {
    return mapUsage(totals && this.remaining(totals));
  }
}
