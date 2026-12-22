import type { Readable, Writable } from "node:stream";
import { Data, Deferred, Effect, Exit, Option, Schema, Scope } from "effect";

export class JsonRpcError extends Error {
  constructor(
    readonly code: number,
    message: string,
    readonly data?: unknown,
  ) {
    super(message);
    this.name = "JsonRpcError";
  }
}

class RequestAborted extends Data.TaggedError("RequestAborted")<{ method: string }> {
  override get message() {
    return `Request ${this.method} aborted`;
  }
}

class RequestTimeout extends Data.TaggedError("RequestTimeout")<{ method: string; timeoutMs: number }> {
  override get message() {
    return `Request ${this.method} timed out after ${this.timeoutMs}ms`;
  }
}

export interface RequestOptions {
  timeoutMs?: number;
  signal?: AbortSignal;
}

// Only the envelope belongs to the transport. The caller decodes each method's payload.
const decodeLine = Schema.decodeUnknownOption(Schema.fromJsonString(Schema.Struct({
  id: Schema.optionalKey(Schema.NullOr(Schema.Union([Schema.String, Schema.Number]))),
  method: Schema.optionalKey(Schema.String),
  params: Schema.optionalKey(Schema.Unknown),
  result: Schema.optionalKey(Schema.Unknown),
  error: Schema.optionalKey(Schema.Unknown),
})));
const isRpcError = Schema.is(Schema.Struct({
  code: Schema.Number,
  message: Schema.String,
  data: Schema.optionalKey(Schema.Unknown),
}));

type NotificationHandler = (params: unknown) => void;
type RequestHandler = (params: unknown) => unknown;

/** JSON-RPC 2.0 over newline-delimited JSON streams. */
export class JsonRpcConnection {
  private readonly closing = Deferred.makeUnsafe<Error | undefined>();
  readonly closed = Effect.runPromise(Deferred.await(this.closing));

  private nextId = 1;
  private buffer = "";
  private readonly pending = new Map<number, Deferred.Deferred<unknown, Error>>();
  private readonly notificationHandlers = new Map<string, Set<NotificationHandler>>();
  private readonly requestHandlers = new Map<string, RequestHandler>();
  private readonly handlers = Scope.makeUnsafe();

  constructor(
    private readonly input: Readable,
    private readonly output: Writable,
    private readonly trace?: (direction: "out" | "in", line: string) => void,
  ) {
    input.setEncoding("utf8");
    input.on("data", this.onData);
    input.on("end", this.onEnd);
    input.on("close", this.onEnd);
    input.on("error", this.onError);
    output.on("error", this.onError);
  }

  get isClosed(): boolean {
    return Deferred.isDoneUnsafe(this.closing);
  }

  request(method: string, params: unknown, { signal, timeoutMs }: RequestOptions = {}): Effect.Effect<unknown, Error> {
    return Effect.gen({ self: this }, function* () {
      if (this.isClosed) return yield* Effect.fail(new Error("JSON-RPC connection closed"));
      if (signal?.aborted) return yield* new RequestAborted({ method });

      const id = this.nextId++;
      const reply = yield* Deferred.make<unknown, Error>();
      const abort = () => Deferred.doneUnsafe(reply, Effect.fail(new RequestAborted({ method })));
      const wait = Deferred.await(reply);
      // Register before writing: a synchronous stream can answer or fail inside write().
      return yield* Effect.acquireUseRelease(
        Effect.sync(() => {
          this.pending.set(id, reply);
          signal?.addEventListener("abort", abort, { once: true });
          this.write({ jsonrpc: "2.0", id, method, params });
        }),
        () => timeoutMs === undefined ? wait : Effect.timeoutOrElse(wait, {
          duration: timeoutMs,
          orElse: () => Effect.fail(new RequestTimeout({ method, timeoutMs })),
        }),
        () => Effect.sync(() => {
          this.pending.delete(id);
          signal?.removeEventListener("abort", abort);
        }),
      );
    });
  }

  notify(method: string, params: unknown): void {
    this.write({ jsonrpc: "2.0", method, params });
  }

  onNotification(method: string, handler: NotificationHandler): () => void {
    const set = this.notificationHandlers.get(method) ?? new Set<NotificationHandler>();
    this.notificationHandlers.set(method, set);
    set.add(handler);
    return () => {
      set.delete(handler);
    };
  }

  onRequest(method: string, handler: RequestHandler): void {
    this.requestHandlers.set(method, handler);
  }

  close(reason?: Error): void {
    if (!Deferred.doneUnsafe(this.closing, Effect.succeed(reason))) return;
    this.input.off("data", this.onData);
    this.input.off("end", this.onEnd);
    this.input.off("close", this.onEnd);
    this.input.off("error", this.onError);
    this.output.off("error", this.onError);
    this.buffer = "";
    this.requestHandlers.clear();
    this.notificationHandlers.clear();
    const failure = Effect.fail(reason ?? new Error("JSON-RPC connection closed"));
    for (const reply of this.pending.values()) Deferred.doneUnsafe(reply, failure);
    this.pending.clear();
    Effect.runFork(Scope.close(this.handlers, Exit.void));
  }

  private write(message: unknown): void {
    if (this.isClosed) return;
    try {
      const line = JSON.stringify(message);
      this.trace?.("out", line);
      this.output.write(`${line}\n`);
    } catch (err) {
      this.close(err instanceof Error ? err : new Error(String(err)));
    }
  }

  private readonly onEnd = () => this.close();
  private readonly onError = (err: Error) => this.close(err);
  private readonly onData = (chunk: string) => {
    this.buffer += chunk;
    let index = this.buffer.indexOf("\n");
    while (index >= 0) {
      const line = this.buffer.slice(0, index).trim();
      this.buffer = this.buffer.slice(index + 1);
      if (line) this.onLine(line);
      index = this.buffer.indexOf("\n");
    }
  };

  private onLine(line: string): void {
    this.trace?.("in", line);
    const decoded = decodeLine(line);
    if (Option.isNone(decoded)) return;
    const { method, id, params, result, error } = decoded.value;
    if (method !== undefined) {
      if (id != null) this.dispatchRequest(method, id, params);
      else this.dispatchNotification(method, params);
      return;
    }
    if (typeof id !== "number") return;
    const reply = this.pending.get(id);
    if (!reply) return;
    if (error == null) {
      Deferred.doneUnsafe(reply, Effect.succeed(result));
    } else {
      const failure = isRpcError(error)
        ? new JsonRpcError(error.code, error.message, error.data)
        : new Error("Malformed JSON-RPC error");
      Deferred.doneUnsafe(reply, Effect.fail(failure));
    }
  }

  private dispatchNotification(method: string, params: unknown): void {
    for (const handler of this.notificationHandlers.get(method) ?? []) {
      try {
        handler(params);
      } catch {
        // A faulty handler must not break the connection.
      }
    }
  }

  private dispatchRequest(method: string, id: string | number, params: unknown): void {
    const handler = this.requestHandlers.get(method);
    if (!handler) {
      this.write({ jsonrpc: "2.0", id, error: { code: -32601, message: `Method not found: ${method}` } });
      return;
    }
    // Permission handlers may wait on the host. Don't retain the connection after close.
    Effect.tryPromise({
      try: async () => handler(params),
      catch: (err) => ({ code: -32603, message: err instanceof Error ? err.message : String(err) }),
    }).pipe(
      Effect.match({
        onSuccess: (result) => this.write({ jsonrpc: "2.0", id, result: result ?? null }),
        onFailure: (error) => this.write({ jsonrpc: "2.0", id, error }),
      }),
      Effect.forkIn(this.handlers, { startImmediately: true }),
      Effect.runSync,
    );
  }
}
