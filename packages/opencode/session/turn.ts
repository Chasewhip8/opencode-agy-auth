import type { LanguageModelV3StreamPart as Part } from "@ai-sdk/provider";
import { Effect, type Exit, Latch } from "effect";
import type { AcpSessionUpdate, PromptResult } from "../acp/wire";
import type { PendingTools } from "../bridge/pending";
import type { Output } from "../model/output";
import { StreamMapper } from "../model/stream";
import { TurnUsage } from "./usage";

type TurnEvent = { kind: "part" | "bridge"; part: Part } | { kind: "violation"; toolName: string };

type Outcome =
  | { kind: "tool-calls" }
  | { kind: "settled"; exit: Exit.Exit<PromptResult, Error> }
  | { kind: "violation"; toolName: string }
  | { kind: "aborted" }
  | { kind: "detached" };

/** One agy prompt can span several SDK calls while waiting for tool results. */
export class LiveTurn {
  private readonly queue: TurnEvent[] = [];
  private readonly signal = Latch.makeUnsafe();
  private readonly parked = new Set<string>();
  private readonly mapper: StreamMapper;
  readonly pendingBridgeParts = new Map<string, Part>();
  readonly usage = new TurnUsage();
  settled: Exit.Exit<PromptResult, Error> | undefined;
  aborted?: unknown;
  done: Effect.Effect<void> = Effect.void;
  detachAbort: (() => void) | undefined;
  interruptWrite?: Effect.Effect<void>;
  answered = false;
  /** Uncommitted steering must be sent again if the reader detaches. */
  hasDeferred = false;
  inputHashes?: string[];

  constructor(idPrefix = "") {
    this.mapper = new StreamMapper(idPrefix);
  }

  get rateLimit() {
    return this.mapper.rateLimit;
  }

  get failedCalls() {
    return this.mapper.failedCalls;
  }

  setAbortSignal(signal: AbortSignal | undefined, onAbort: (reason: unknown) => void) {
    this.detachAbort?.();
    this.detachAbort = undefined;
    if (!signal) return;
    const listener = () => onAbort(signal.reason);
    if (signal.aborted) return listener();
    signal.addEventListener("abort", listener, { once: true });
    this.detachAbort = () => signal.removeEventListener("abort", listener);
  }

  wake() {
    this.signal.openUnsafe();
  }

  settle(exit: Exit.Exit<PromptResult, Error>) {
    this.settled = exit;
    this.detachAbort?.();
    this.wake();
  }

  park(id: string) {
    this.parked.add(id);
    this.flushParked();
    this.wake();
  }

  private flushParked() {
    for (const [id, part] of this.pendingBridgeParts) {
      if (!this.parked.has(id)) break;
      this.pendingBridgeParts.delete(id);
      this.queue.push({ kind: "bridge", part });
    }
  }

  // agy can abandon advertised calls before permission or MCP claim.
  private dropUnclaimed(id: string, pending: PendingTools) {
    if (this.parked.has(id) || !this.pendingBridgeParts.delete(id)) return;
    pending.drop(id);
    this.flushParked();
  }

  finishCalls(pending: PendingTools) {
    for (const id of this.pendingBridgeParts.keys()) this.dropUnclaimed(id, pending);
    for (const id of this.parked) pending.abandonById(id);
  }

  receive(update: AcpSessionUpdate, pending: PendingTools, role: "primary" | "side") {
    const terminal =
      (update.sessionUpdate === "tool_call" || update.sessionUpdate === "tool_call_update") &&
      (update.status === "failed" || update.status === "completed");
    if (terminal && update.sessionUpdate === "tool_call_update") this.dropUnclaimed(update.toolCallId, pending);
    if (update.sessionUpdate === "usage_update") this.usage.observe(update);
    const { parts, bridgeCall, violation } = this.mapper.map(update);
    for (const part of parts) {
      if (!bridgeCall || part.type !== "tool-call" || part.toolCallId !== bridgeCall.callId) {
        this.queue.push({ kind: "part", part });
        continue;
      }
      if (role === "side" || terminal) continue;
      pending.expect(bridgeCall);
      this.pendingBridgeParts.set(bridgeCall.callId, part);
      this.flushParked();
    }
    if (violation) this.queue.push({ kind: "violation", toolName: violation.toolName });
    this.wake();
    return violation;
  }

  read(output: Output) {
    return Effect.acquireUseRelease(
      Effect.sync(() => {
        output.onCancel = () => this.wake();
      }),
      () => this.drain(output),
      () =>
        Effect.sync(() => {
          output.onCancel = undefined;
        }),
    );
  }

  private readonly drain = Effect.fnUntraced(function* (this: LiveTurn, output: Output): Effect.fn.Return<Outcome> {
    let emittedBridgeCall = false;
    for (;;) {
      if (output.closed) return { kind: "detached" };
      for (let event = this.queue.shift(); event; event = this.queue.shift()) {
        if (event.kind === "violation") return event;
        output.emit(event.part);
        if (event.part.type === "text-delta" || event.part.type === "tool-call") this.answered = true;
        if (event.kind === "bridge") emittedBridgeCall = true;
      }
      if (this.aborted !== undefined) return { kind: "aborted" };
      if (emittedBridgeCall && (this.settled || this.pendingBridgeParts.size === 0)) {
        output.emit(...(this.settled ? this.mapper.finish() : this.mapper.flush()));
        return { kind: "tool-calls" };
      }
      if (this.settled) {
        output.emit(...this.mapper.finish());
        return { kind: "settled", exit: this.settled };
      }
      yield* this.signal.await;
      yield* this.signal.close;
    }
  });
}
