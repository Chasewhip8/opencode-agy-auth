import { Deferred, Effect, Predicate } from "effect";
import { STILL_RUNNING_TEXT } from "../constants";
import { type BridgeCall, stripToolSummary } from "./permission";

export type ToolImage = { data: string; mimeType: string };
export type ToolOutcome = { text: string; isError: boolean; images?: ToolImage[] };
export type ToolResult = { toolCallId: string; outcome: ToolOutcome };
export type LateResult = { callId: string; outcome: ToolOutcome };

function canonical(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(canonical).join(",")}]`;
  if (Predicate.isObject(value)) {
    return `{${Object.keys(value)
      .sort()
      .map((k) => `${JSON.stringify(k)}:${canonical(value[k])}`)
      .join(",")}}`;
  }
  return JSON.stringify(value) ?? "null";
}

interface ExpectedCall {
  kind: "expected";
  callId: string;
  toolName: string;
  canon: string;
  early?: ToolOutcome;
}

type WaitingCall = { kind: "waiting"; callId: string; result: Deferred.Deferred<ToolOutcome> };
type Entry = ExpectedCall | WaitingCall | { kind: "late" };

// A late envelope can complete after a later sibling. Only reorder the calls
// still waiting together, never entries already handed off to OpenCode.
export function orderWaiting<T>(entries: Map<string, T>, ids: readonly string[]) {
  for (const id of ids) {
    const entry = entries.get(id);
    if (entry === undefined) continue;
    entries.delete(id);
    entries.set(id, entry);
  }
}

export class PendingTools {
  private readonly entries = new Map<string, Entry>();
  private late: LateResult[] = [];

  constructor(
    private readonly opts: {
      softTimeoutMs: number | null;
      onClaim?: (callId: string) => void;
    },
  ) {}

  get size(): number {
    return this.entries.size;
  }

  has(callId: string): boolean {
    return this.entries.has(callId);
  }

  expect(call: BridgeCall, waiting?: readonly string[]): void {
    this.entries.set(call.callId, {
      kind: "expected",
      callId: call.callId,
      toolName: call.toolName,
      canon: canonical(stripToolSummary(call.input)),
    });
    if (waiting) orderWaiting(this.entries, waiting);
  }

  // MCP tools/call doesn't carry the ACP call ID.
  private find(toolName: string, input: unknown): ExpectedCall | undefined {
    const canon = canonical(stripToolSummary(input));
    let fallback: ExpectedCall | undefined;
    for (const entry of this.entries.values()) {
      if (entry.kind !== "expected" || entry.toolName !== toolName) continue;
      if (entry.canon === canon) return entry;
      fallback ??= entry;
    }
    return fallback;
  }

  claim(toolName: string, input: unknown): Promise<ToolOutcome> {
    const entry = this.find(toolName, input);
    if (!entry) {
      return Promise.resolve({ text: `No pending OpenCode tool call for ${toolName}`, isError: true });
    }
    const { callId, early } = entry;
    const waiting: WaitingCall = { kind: "waiting", callId, result: Deferred.makeUnsafe<ToolOutcome>() };
    this.entries.set(callId, waiting);
    this.opts.onClaim?.(callId);
    if (early) {
      this.entries.delete(callId);
      return Promise.resolve(early);
    }
    const wait = Deferred.await(waiting.result);
    const ms = this.opts.softTimeoutMs;
    if (ms === null) return Effect.runPromise(wait);
    return Effect.runPromise(
      wait.pipe(
        Effect.timeoutOrElse({
          duration: ms,
          orElse: () => {
            this.routeLate(waiting);
            return Effect.succeed({ text: STILL_RUNNING_TEXT, isError: false });
          },
        }),
      ),
    );
  }

  // MCP can reject a call that OpenCode is already running.
  abandon(toolName: string, input: unknown): void {
    const entry = this.find(toolName, input);
    if (!entry) return;
    this.opts.onClaim?.(entry.callId);
    this.routeLate(entry);
  }

  // A permission request can park a call without a matching MCP request.
  abandonById(callId: string): boolean {
    const entry = this.entries.get(callId);
    if (entry?.kind !== "expected") return false;
    this.routeLate(entry);
    return true;
  }

  private routeLate(entry: ExpectedCall | WaitingCall): void {
    const { callId } = entry;
    if (this.entries.get(callId) !== entry) return;
    this.entries.set(callId, { kind: "late" });
    if (entry.kind === "expected" && entry.early) this.resolve(callId, entry.early);
  }

  drop(callId: string): boolean {
    return this.entries.get(callId)?.kind === "expected" && this.entries.delete(callId);
  }

  withdraw(callId: string): void {
    const entry = this.entries.get(callId);
    this.entries.delete(callId);
    if (entry?.kind === "waiting") {
      Deferred.doneUnsafe(entry.result, Effect.succeed({ text: "agy ended the call before execution", isError: true }));
    }
  }

  resolveBatch(results: readonly ToolResult[]): ToolResult[] {
    // OpenCode can return results in completion order. The map retains ACP's issue order.
    if (!results.length) return [];
    const order = new Map(Array.from(this.entries.keys(), (id, index) => [id, index]));
    const rank = (result: ToolResult) => order.get(result.toolCallId) ?? order.size;
    const unmatched: ToolResult[] = [];
    for (const result of results.toSorted((a, b) => rank(a) - rank(b))) {
      if (!this.resolve(result.toolCallId, result.outcome)) unmatched.push(result);
    }
    return unmatched;
  }

  resolve(callId: string, outcome: ToolOutcome): boolean {
    const entry = this.entries.get(callId);
    if (!entry) return false;
    if (entry.kind === "expected") {
      entry.early = outcome;
      return true;
    }
    this.entries.delete(callId);
    if (entry.kind === "late") this.late.push({ callId, outcome });
    else Deferred.doneUnsafe(entry.result, Effect.succeed(outcome));
    return true;
  }

  rejectAll(text: string): void {
    for (const entry of this.entries.values()) {
      if (entry.kind === "waiting") Deferred.doneUnsafe(entry.result, Effect.succeed({ text, isError: true }));
    }
    this.entries.clear();
  }

  takeLateResults(): LateResult[] {
    const out = this.late;
    this.late = [];
    return out;
  }

  requeueLateResults(items: LateResult[]): void {
    if (items.length > 0) this.late.unshift(...items);
  }
}
