import type { LanguageModelV3StreamPart as Part } from "@ai-sdk/provider";
import { Effect, type Exit, Latch } from "effect";
import type { AcpSessionUpdate, AcpToolCall, PromptResult } from "../acp/wire";
import { orderWaiting, type PendingTools } from "../bridge/pending";
import { refineMcpCall } from "../bridge/permission";
import type { McpBridge } from "../bridge/server";
import { BRIDGE_TOOL_NAME } from "../constants";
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
  // Only this prompt's announcements can authorize a handoff. A null entry
  // closes the ID against late updates, duplicate requests and replays.
  private readonly calls = new Map<string, AcpToolCall | null>();
  private acceptingCalls = true;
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

  finishCalls(pending: PendingTools) {
    this.acceptingCalls = false;
    this.calls.clear();
    // agy can abandon advertised calls before permission or MCP claim.
    for (const id of this.pendingBridgeParts.keys()) {
      if (!this.parked.has(id)) {
        this.pendingBridgeParts.delete(id);
        pending.drop(id);
      }
    }
    this.flushParked();
    for (const id of this.parked) pending.abandonById(id);
  }

  permissionCall(request: AcpToolCall) {
    const previous = this.calls.get(request.toolCallId);
    if (!previous || this.parked.has(request.toolCallId) || this.aborted !== undefined || this.settled) return;
    if (request.status === "failed" || request.status === "completed") return;
    if (previous.name !== BRIDGE_TOOL_NAME) return previous;
    if (!this.acceptingCalls) return;
    return refineMcpCall(previous, request);
  }

  approveCall(call: AcpToolCall, pending: PendingTools, bridge: McpBridge) {
    const id = call.toolCallId;
    // A full permission snapshot may be the first usable envelope.
    if (!this.pendingBridgeParts.has(id)) this.receive({ ...call, sessionUpdate: "tool_call" }, pending, bridge);
    if (this.pendingBridgeParts.has(id)) this.park(id);
  }

  closeCall(id: string, pending: PendingTools) {
    this.calls.set(id, null);
    // A permission or MCP claim can arrive before an earlier sibling parks.
    // Never dispatch a call that went terminal while it was still waiting.
    const queued = this.queue.findIndex(
      (e) => e.kind === "bridge" && e.part.type === "tool-call" && e.part.toolCallId === id,
    );
    if (queued !== -1) this.queue.splice(queued, 1);
    if (this.pendingBridgeParts.delete(id) || queued !== -1) {
      this.parked.delete(id);
      pending.withdraw(id);
      this.flushParked();
    }
    this.wake();
  }

  receive(update: AcpSessionUpdate, pending: PendingTools, bridge: McpBridge | undefined) {
    let refined = false;
    if (update.sessionUpdate === "tool_call" || update.sessionUpdate === "tool_call_update") {
      if (!this.acceptingCalls) return;
      const id = update.toolCallId;
      const previous = this.calls.get(id);
      if (update.status === "failed" || update.status === "completed") {
        this.closeCall(id, pending);
      } else if (previous === null) {
        return;
      } else if (previous?.name === BRIDGE_TOOL_NAME) {
        const call = refineMcpCall(previous, update);
        if (!call) return this.closeCall(id, pending);
        // An update may complete an announcement. The mapper deduplicates
        // already-emitted calls and never queues an incomplete one.
        update = { ...call, sessionUpdate: "tool_call" };
        this.calls.set(id, call);
        refined = true;
      } else if (update.sessionUpdate === "tool_call" && !previous) {
        this.calls.set(id, update);
      }
    }
    if (update.sessionUpdate === "usage_update") this.usage.observe(update);
    const { parts, bridgeCall, violation } = this.mapper.map(update);
    for (const part of parts) {
      if (!bridgeCall || part.type !== "tool-call" || part.toolCallId !== bridgeCall.callId) {
        this.queue.push({ kind: "part", part });
        continue;
      }
      // A removed tool still gets its MCP error, but is never dispatched.
      if (!bridge?.isActive(bridgeCall.toolName) || !bridge.accepts(bridgeCall)) continue;
      this.pendingBridgeParts.set(bridgeCall.callId, part);
      const waiting =
        refined && this.pendingBridgeParts.size > 1
          ? [...this.calls.keys()].filter((id) => this.pendingBridgeParts.has(id))
          : undefined;
      if (waiting) orderWaiting(this.pendingBridgeParts, waiting);
      pending.expect(bridgeCall, waiting);
      this.flushParked();
    }
    if (violation) {
      this.acceptingCalls = false;
      this.queue.push({ kind: "violation", toolName: violation.toolName });
    }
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
