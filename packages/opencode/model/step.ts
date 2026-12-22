import type { LanguageModelV3Usage } from "@ai-sdk/provider";
import { Cause, Clock, Effect, Exit, Fiber } from "effect";
import type { AcpContentBlock, PromptResult } from "../acp/wire";
import type { LateResult } from "../bridge/pending";
import { AgyAcpError, toAgyError, toStreamError } from "../errors";
import type { LiveSession } from "../session/live";
import { hashMessage } from "../session/prompt";
import { interruptRecord, type SessionRecord } from "../session/record";
import { trailingUserStartIndex } from "../session/sync";
import type { LiveTurn } from "../session/turn";
import { authKeyOf, type ModelRequest } from "./request";
import { mapStopReason } from "./stream";

type Step = { request: ModelRequest; live: LiveSession; hashes: string[] };
type Completion = { kind: "settled"; turn: LiveTurn; result: PromptResult };
type DriveResult = Completion | { kind: "tool-calls" } | { kind: "stopped" };
type Attempt = "primary" | "side" | "retry";

const EMPTY_REPLY_TEXT =
  "agy ended the turn without an answer (thinking only, no text or tool call). Retry the request.";
const EMPTY_CHECKPOINT = /^<conversation-checkpoint>\s*<\/conversation-checkpoint>$/;
const ZERO_USAGE: LanguageModelV3Usage = {
  inputTokens: { total: 0, noCache: 0, cacheRead: 0, cacheWrite: 0 },
  outputTokens: { total: 0, text: 0, reasoning: 0 },
};

function lateBlocks(late: LateResult[]): AcpContentBlock[] {
  return late.flatMap(({ callId, outcome }): AcpContentBlock[] => [
    {
      type: "text",
      text: `<tool-result id="${callId}"${outcome.isError ? ' error="true"' : ""}>\n${outcome.text}\n</tool-result>`,
    },
    ...(outcome.images ?? []).map((i): AcpContentBlock => ({ type: "image", data: i.data, mimeType: i.mimeType })),
  ]);
}

/** Denying one call in a parallel batch can cause agy to end the whole turn. */
function failedCallsNudge({ turn, result }: Completion): AcpContentBlock | undefined {
  const failed = turn.failedCalls;
  if (result.stopReason !== "end_turn" || failed.length === 0) return undefined;
  return {
    type: "text",
    text:
      `agy ended your turn after these built-in calls failed: ${[...new Set(failed)].join(", ")}. ` +
      "Continue the task. To read a file, use the OpenCode read tool through call_mcp_tool.",
  };
}

function save({ deps }: ModelRequest, key: string, record: SessionRecord) {
  return deps.store.set(key, record).pipe(
    Effect.catch((error) =>
      Effect.sync(() => deps.log("warn", `agy-acp: could not save session state: ${error.message}`)),
    ),
    Effect.uninterruptible,
  );
}

export const markInterrupted = Effect.fnUntraced(function* (
  request: ModelRequest,
  live: LiveSession,
  submitted?: string[],
) {
  live.initialSync = undefined;
  if (live.config.role === "side" || !live.agySessionId) return;
  live.record = interruptRecord(live.agySessionId, live.fingerprint, live.record, submitted);
  yield* save(request, live.config.key, live.record);
});

const checkpoint = Effect.fnUntraced(function* ({ request, live, hashes }: Step, pending?: LiveTurn) {
  live.initialSync = undefined;
  if (live.config.role === "side" || !live.agySessionId) return;
  live.record = {
    agySessionId: live.agySessionId,
    fingerprint: live.fingerprint,
    authKey: authKeyOf(live.config.auth),
    messageHashes: hashes,
    interrupted: false,
    ...(pending && { pendingTurn: true, deliveredCount: pending.inputHashes?.length ?? hashes.length }),
    updatedAt: yield* Clock.currentTimeMillis,
  };
  yield* save(request, live.config.key, live.record);
});

const abortTurn = Effect.fnUntraced(function* ({ request, live }: Step, turn: LiveTurn, reason: unknown) {
  if (turn.settled || turn.aborted !== undefined) return;
  turn.aborted = reason ?? new Error("Aborted");
  live.cancelTurn();
  yield* markInterrupted(request, live, turn.inputHashes);
  turn.wake();
});

function rateLimitError(limit: string) {
  const detail = /[.!?]$/.test(limit) ? limit : `${limit}.`;
  const hint = /usage limit reached|quota reached|NON_RETRYABLE_QUOTA_EXCEEDED/i.test(limit)
    ? "Wait for the quota to reset or switch model."
    : "agy already retried; wait for the quota to reset or switch model.";
  return new AgyAcpError("rate_limited", `agy reported ${detail} ${hint}`);
}

const drive = Effect.fnUntraced(function* (
  step: Step,
  turn: LiveTurn,
  deferredFrom?: number,
): Effect.fn.Return<DriveResult, Error> {
  const { request, live, hashes } = step;
  const { signal, output, deps } = request;
  turn.inputHashes = deferredFrom === undefined ? hashes : hashes.slice(0, deferredFrom);
  turn.detachAbort?.();
  const outcome = yield* turn.read(output).pipe(Effect.onInterrupt(() => abortTurn(step, turn, signal?.reason)));

  // An MCP prompt can remain parked after the caller's fiber has exited.
  if (outcome.kind === "detached" || outcome.kind === "tool-calls") {
    if (!turn.settled) {
      turn.setAbortSignal(signal, (reason) => {
        turn.interruptWrite = Fiber.join(Effect.runFork(abortTurn(step, turn, reason)));
      });
    }
    if (outcome.kind === "detached") return { kind: "stopped" };
    turn.answered = false;
    yield* checkpoint(step, turn);
    const usage = turn.usage.pause(live.usage);
    output.emit({ type: "finish", finishReason: { unified: "tool-calls", raw: undefined }, usage });
    return outcome;
  }
  turn.detachAbort?.();
  if (outcome.kind === "aborted") {
    if (turn.interruptWrite) yield* turn.interruptWrite;
    output.error(turn.aborted);
    return { kind: "stopped" };
  }
  if (outcome.kind === "violation") {
    const { toolName } = outcome;
    live.pending.rejectAll(`agy tool ${toolName} is not allowed`);
    yield* markInterrupted(request, live, turn.inputHashes);
    const hint = toolName === "read_file" ? " To read a file, use the OpenCode read tool through call_mcp_tool." : "";
    output.error(
      new AgyAcpError(
        "other",
        `agy tried to use the built-in tool "${toolName}", which the google-agy-acp provider does not allow. The turn was cancelled.${hint}`,
      ),
    );
    return { kind: "stopped" };
  }

  live.turn = undefined;
  if (Exit.isFailure(outcome.exit)) {
    const error = toAgyError(Cause.squash(outcome.exit.cause));
    yield* markInterrupted(request, live, turn.inputHashes);
    if (error.code === "crash" || live.dead) {
      live.pending.rejectAll(error.message);
      if (live.config.role === "primary" && deps.pool.get(live.config.key) === live) {
        yield* deps.pool.release(live.config.key);
      }
    }
    output.error(toStreamError(error, deps.now?.()));
    return { kind: "stopped" };
  }
  if (turn.rateLimit !== undefined) {
    yield* markInterrupted(request, live, turn.inputHashes);
    output.error(toStreamError(rateLimitError(turn.rateLimit), deps.now?.()));
    return { kind: "stopped" };
  }
  live.usage.remember(turn.usage.contextUsed);
  return { kind: "settled", turn, result: outcome.exit.value };
});

const finish = Effect.fnUntraced(function* (
  step: Step,
  completed: Completion | undefined,
  attempt?: Attempt,
): Effect.fn.Return<"empty" | undefined> {
  const { request, live } = step;
  if (completed && !completed.turn.answered) {
    yield* markInterrupted(request, live, completed.turn.inputHashes);
    if (attempt === "side") return "empty";
    request.output.error(new AgyAcpError("empty_reply", EMPTY_REPLY_TEXT));
    return;
  }
  yield* checkpoint(step);
  request.output.emit({
    type: "finish",
    finishReason: completed ? mapStopReason(completed.result.stopReason) : { unified: "stop", raw: undefined },
    usage: completed ? completed.turn.usage.finish(completed.result.usage) : ZERO_USAGE,
  });
  return undefined;
});

function deferredStart({ request, live }: Step) {
  const record = live.record;
  if (record?.deliveredCount !== undefined && record.deliveredCount < record.messageHashes.length)
    return record.deliveredCount;
  return trailingUserStartIndex(request.prompt);
}

export const runStep = Effect.fn("agy.step")(function* (
  request: ModelRequest,
  live: LiveSession,
  input: AcpContentBlock[],
  attempt: Attempt = "primary",
) {
  const hashes = request.prompt.filter((m) => m.role !== "system").map(hashMessage);
  const step = { request, live, hashes };
  const deferred = live.takeDeferredBlocks();
  const restoreDeferred = () =>
    Effect.sync(() => {
      if (!live.dead) live.deferBlocks(deferred);
    });
  const pending = [...deferred, ...input];
  const resumed = live.turn;
  let last: Completion | undefined;
  let nudged = false;
  if (resumed) {
    const from = pending.length ? deferredStart(step) : undefined;
    const outcome = yield* drive(step, resumed, from).pipe(Effect.onInterrupt(restoreDeferred));
    if (outcome.kind !== "settled") {
      if (outcome.kind === "tool-calls") live.deferBlocks(pending);
      else yield* restoreDeferred();
      return;
    }
    last = outcome;
    const nudge = failedCallsNudge(outcome);
    if (nudge && pending.length === 0) {
      pending.push(nudge);
      nudged = true;
    }
  }

  const late = live.pending.takeLateResults();
  const blocks = [...lateBlocks(late), ...pending].filter(
    (block) => block.type !== "text" || (block.text.trim() !== "" && !EMPTY_CHECKPOINT.test(block.text)),
  );
  if (!blocks.length) return yield* finish(step, last);
  const prefix = attempt === "retry" ? "r1-" : "";
  const nextPrefix = () => `${prefix}t${++live.turnSeq}-`;
  yield* live.selectModel(request.modelId, request.report).pipe(
    Effect.onError(() =>
      Effect.sync(() => {
        if (live.dead) return;
        live.deferBlocks(deferred);
        live.pending.requeueLateResults(late);
      }),
    ),
  );
  const turn = yield* live.startTurn(blocks, resumed ? nextPrefix() : prefix, request.report);
  turn.hasDeferred = deferred.length > 0;
  const outcome = yield* drive(step, turn).pipe(Effect.onInterrupt(restoreDeferred));
  if (outcome.kind !== "settled") {
    if (outcome.kind === "tool-calls") turn.hasDeferred = false;
    else yield* restoreDeferred();
    return;
  }
  const nudge = nudged ? undefined : failedCallsNudge(outcome);
  if (!nudge) return yield* finish(step, outcome, attempt);
  const followup = yield* live.startTurn([nudge], nextPrefix(), request.report);
  const next = yield* drive(step, followup);
  if (next.kind !== "settled") return;
  followup.answered ||= turn.answered;
  return yield* finish(step, next, attempt);
});
