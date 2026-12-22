#!/usr/bin/env node
import { Data, Effect, Fiber, FiberSet, Predicate, Result, Semaphore, Stream } from "effect";

type Message = Record<string, unknown>;

class BridgeFailure extends Data.TaggedError("BridgeFailure")<{ id: unknown; message: string }> {}

function failure(id: unknown, cause: unknown) {
  const reason = cause instanceof Error ? cause.message : String(cause);
  return new BridgeFailure({ id, message: `OpenCode bridge unreachable: ${reason}` });
}

function errorReply(id: unknown, message: string) {
  return { jsonrpc: "2.0", id, error: { code: -32000, message } };
}

function parseLine(line: string): Result.Result<Message, void> {
  if (!line.trim()) return Result.failVoid;
  const parsed = Result.try((): unknown => JSON.parse(line));
  if (Result.isFailure(parsed)) {
    process.stderr.write("bridge-proxy: ignoring non-JSON input line\n");
    return Result.failVoid;
  }
  return Predicate.isObject(parsed.success) ? Result.succeed(parsed.success) : Result.failVoid;
}

function parseReplies(response: Response, body: string, id: unknown): unknown[] {
  if (!body.trim()) {
    return !response.ok && id !== undefined ? [errorReply(id, `OpenCode bridge returned HTTP ${response.status}`)] : [];
  }
  if (response.headers.get("content-type")?.includes("text/event-stream")) {
    const replies: unknown[] = [];
    for (const block of body.split(/\r?\n\r?\n/)) {
      const data = block
        .split(/\r?\n/)
        .filter((line) => line.startsWith("data:"))
        .map((line) => line.slice(5).trimStart())
        .join("\n");
      if (data) replies.push(JSON.parse(data));
    }
    return replies;
  }
  const parsed: unknown = JSON.parse(body);
  return Array.isArray(parsed) ? parsed : [parsed];
}

// Node also emits each write callback's error on the stream.
process.stdout.on("error", () => {});

function write(message: unknown) {
  return Effect.callback<void, Error>((resume) => {
    process.stdout.write(`${JSON.stringify(message)}\n`, (error) => resume(error ? Effect.fail(error) : Effect.void));
  });
}

const post = Effect.fnUntraced(function* (message: Message, sessionId: string | undefined) {
  const { AGY_ACP_BRIDGE_URL: url, AGY_ACP_BRIDGE_TOKEN: token } = process.env;
  if (!url || !token)
    return yield* Effect.fail(failure(message.id, "AGY_ACP_BRIDGE_URL or AGY_ACP_BRIDGE_TOKEN is not set"));
  return yield* Effect.tryPromise({
    try: async (signal) => {
      const response = await fetch(url, {
        method: "POST",
        headers: {
          Authorization: `Bearer ${token}`,
          "Content-Type": "application/json",
          Accept: "application/json, text/event-stream",
          ...(sessionId && message.method !== "initialize" && { "Mcp-Session-Id": sessionId }),
        },
        body: JSON.stringify(message),
        signal,
      });
      const replies = parseReplies(response, await response.text(), message.id);
      return { replies, sessionId: response.headers.get("mcp-session-id") ?? undefined };
    },
    catch: (cause) => failure(message.id, cause),
  });
});

type Handshake = Effect.Effect<string | undefined, Error>;

const proxy = Effect.gen(function* () {
  const output = yield* Semaphore.make(1);
  const requests = yield* FiberSet.make<string | undefined, Error>();
  const forward = Effect.fnUntraced(function* (ready: Handshake, message: Message) {
    const sessionId = yield* ready;
    const response = yield* post(message, sessionId);
    for (const reply of response.replies) {
      // agy drops id-less errors from pre-initialize server/discover.
      if (Predicate.isObject(reply) && reply.error && reply.id == null && message.id != null) reply.id = message.id;
      yield* output.withPermit(write(reply));
    }
    return response.sessionId;
  });

  const input = Stream.fromAsyncIterable<Uint8Array, Error>(process.stdin, (cause) => new Error(String(cause))).pipe(
    Stream.decodeText(),
    Stream.splitLines,
    Stream.filterMap(parseLine),
    Stream.runFoldEffect(
      (): Handshake => Effect.succeed(undefined),
      (ready, message) =>
        Effect.gen(function* () {
          const fiber = yield* FiberSet.run(requests, forward(ready, message));
          // Only initialize is a barrier. Waiting on a tool call would deadlock parallel batches.
          return message.method === "initialize" ? Fiber.join(fiber) : ready;
        }),
    ),
  );
  yield* Effect.raceFirst(input, FiberSet.join(requests));
}).pipe(Effect.scoped);

const report = Effect.fnUntraced(function* (error: Error) {
  if ("code" in error && error.code === "EPIPE") return;
  process.exitCode = 1;
  process.stderr.write(`bridge-proxy: ${error.message}\n`);
  if (error instanceof BridgeFailure && error.id != null) {
    yield* Effect.ignore(write(errorReply(error.id, error.message)));
  }
});

await Effect.runPromise(proxy.pipe(Effect.catch(report), Effect.ensuring(Effect.sync(() => process.stdin.destroy()))));
