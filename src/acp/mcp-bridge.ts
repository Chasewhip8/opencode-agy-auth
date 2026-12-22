import { randomBytes, timingSafeEqual } from "node:crypto";
import { createServer, type IncomingMessage, type Server as HttpServer, type ServerResponse } from "node:http";
import { Ajv, type ValidateFunction } from "ajv";
import { Server } from "@modelcontextprotocol/sdk/server/index.js";
import { StreamableHTTPServerTransport } from "@modelcontextprotocol/sdk/server/streamableHttp.js";
import { CallToolRequestSchema, isInitializeRequest, ListToolsRequestSchema } from "@modelcontextprotocol/sdk/types.js";
import { Deferred, Effect, Predicate, type Scope, ScopedRef } from "effect";
import { CANCELLED_TEXT, STILL_RUNNING_TEXT, TOOL_REMOVED_TEXT } from "./constants";
import { stripToolSummary } from "./stream-map";
import { toolSignature } from "./tool-signature";

export type JSONSchema7 = Record<string, unknown>;

export interface BridgeToolDef {
  name: string;
  description?: string;
  inputSchema: JSONSchema7;
}

export interface BridgeCall {
  /** ACP toolCallId. */
  callId: string;
  toolName: string;
  input: unknown;
}

export type ToolImage = { data: string; mimeType: string };
/** An OpenCode tool result as agy sees it: text plus optional base64 images. */
export type ToolOutcome = { text: string; isError: boolean; images?: ToolImage[] };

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

interface Entry {
  callId: string;
  toolName: string;
  canon: string;
  claimed: boolean;
  timedOut: boolean;
  early?: ToolOutcome;
  result?: Deferred.Deferred<ToolOutcome>;
}

export class PendingTools {
  private readonly entries = new Map<string, Entry>();
  private late: Array<{ callId: string; outcome: ToolOutcome }> = [];

  constructor(
    private readonly opts: {
      softTimeoutMs: number | null;
      /** Called when the MCP client claims an expected call (agy's tools/call arrived). */
      onClaim?: (callId: string) => void;
    },
  ) {}

  get size(): number {
    return this.entries.size;
  }

  has(callId: string): boolean {
    return this.entries.has(callId);
  }

  expect(call: BridgeCall): void {
    this.entries.set(call.callId, {
      callId: call.callId,
      toolName: call.toolName,
      canon: canonical(stripToolSummary(call.input)),
      claimed: false,
      timedOut: false,
    });
  }

  /** First unclaimed entry for `toolName` with equal input, else the first unclaimed one for `toolName`. */
  private find(toolName: string, input: unknown): Entry | undefined {
    const canon = canonical(stripToolSummary(input));
    let fallback: Entry | undefined;
    for (const entry of this.entries.values()) {
      if (entry.claimed || entry.toolName !== toolName) continue;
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
    entry.claimed = true;
    this.opts.onClaim?.(entry.callId);
    if (entry.early) {
      this.entries.delete(entry.callId);
      return Promise.resolve(entry.early);
    }
    entry.result = Deferred.makeUnsafe<ToolOutcome>();
    const wait = Deferred.await(entry.result);
    const ms = this.opts.softTimeoutMs;
    if (ms === null) return Effect.runPromise(wait);
    return Effect.runPromise(wait.pipe(Effect.timeoutOrElse({
      duration: ms,
      orElse: () => {
        entry.timedOut = true;
        return Effect.succeed({ text: STILL_RUNNING_TEXT, isError: false });
      },
    })));
  }

  /**
   * agy's call was refused before reaching OpenCode (invalid input), but OpenCode
   * already saw the tool call and may still run it. Claims the matching entry as
   * soft-timed-out, so OpenCode's result is delivered later as a late result and
   * the entry can never be handed to another call.
   */
  abandon(toolName: string, input: unknown): void {
    const entry = this.find(toolName, input);
    if (!entry) return;
    this.opts.onClaim?.(entry.callId);
    this.abandonEntry(entry);
  }

  /**
   * Marks an unclaimed call as soft-timed-out by id when agy settles the turn
   * after parking it via permission without ever invoking the MCP bridge.
   */
  abandonById(callId: string): boolean {
    const entry = this.entries.get(callId);
    if (!entry || entry.claimed) return false;
    this.abandonEntry(entry);
    return true;
  }

  private abandonEntry(entry: Entry): void {
    entry.claimed = true;
    if (entry.early) {
      this.entries.delete(entry.callId);
      this.late.push({ callId: entry.callId, outcome: entry.early });
      return;
    }
    entry.timedOut = true;
  }

  /** Removes an expected call that agy abandoned before ever parking or claiming it. */
  drop(callId: string): boolean {
    const entry = this.entries.get(callId);
    if (!entry || entry.claimed) return false;
    this.entries.delete(callId);
    return true;
  }

  resolve(callId: string, outcome: ToolOutcome): boolean {
    const entry = this.entries.get(callId);
    if (!entry) return false;
    if (entry.timedOut) {
      this.entries.delete(callId);
      this.late.push({ callId, outcome });
      return true;
    }
    if (entry.result) {
      this.entries.delete(callId);
      Deferred.doneUnsafe(entry.result, Effect.succeed(outcome));
      return true;
    }
    entry.early = outcome;
    return true;
  }

  rejectAll(text: string): void {
    for (const entry of this.entries.values()) {
      if (entry.result) Deferred.doneUnsafe(entry.result, Effect.succeed({ text, isError: true }));
    }
    this.entries.clear();
  }

  takeLateResults(): Array<{ callId: string; outcome: ToolOutcome }> {
    const out = this.late;
    this.late = [];
    return out;
  }

  requeueLateResults(items: Array<{ callId: string; outcome: ToolOutcome }>): void {
    if (items.length > 0) this.late.unshift(...items);
  }
}

function tokenMatches(header: string | undefined, token: string): boolean {
  const prefix = "Bearer ";
  if (!header?.startsWith(prefix)) return false;
  const given = Buffer.from(header.slice(prefix.length));
  const want = Buffer.from(token);
  return given.length === want.length && timingSafeEqual(given, want);
}

function errorResult(text: string) {
  return { content: [{ type: "text" as const, text }], isError: true };
}

interface BridgeOptions {
  tools: BridgeToolDef[];
  pending: PendingTools;
  log?: (msg: string) => void;
}

function closeHttp(http: HttpServer) {
  return Effect.callback<void>((resume) => {
    http.close(() => resume(Effect.void));
    http.closeAllConnections();
  });
}

function listen(http: HttpServer) {
  return Effect.callback<string, Error>((resume) => {
    const onError = (error: Error) => resume(Effect.fail(error));
    http.once("error", onError);
    http.listen(0, "127.0.0.1", () => {
      http.off("error", onError);
      const address = http.address();
      if (!address || typeof address === "string") return resume(Effect.fail(new Error("No MCP listener address")));
      resume(Effect.succeed(`http://127.0.0.1:${address.port}/mcp`));
    });
  });
}

export class McpBridge {
  private readonly client = Deferred.makeUnsafe<boolean>();
  private closed = false;
  private activeTools: ReadonlySet<string>;
  private readonly acquireTransport: Effect.Effect<StreamableHTTPServerTransport, Error, Scope.Scope>;
  readonly token = randomBytes(32).toString("hex");
  url = "";

  private constructor(private readonly opts: BridgeOptions) {
    const { tools, pending, log } = opts;
    this.activeTools = new Set(tools.map((tool) => tool.name));
    const ajv = new Ajv({ strict: false, allErrors: true });
    const validators = new Map<string, ValidateFunction>();
    for (const tool of tools) {
      try {
        const { $schema: _ignored, ...schema } = tool.inputSchema;
        validators.set(tool.name, ajv.compile(schema));
      } catch (error) {
        log?.(
          `schema for tool ${tool.name} could not be compiled, accepting any input: ${
            error instanceof Error ? error.message : String(error)
          }`,
        );
      }
    }

    const makePair = () => {
      const mcp = new Server({ name: "opencode-bridge", version: "1.0.0" }, { capabilities: { tools: {} } });
      const transport = new StreamableHTTPServerTransport({
        sessionIdGenerator: () => randomBytes(16).toString("hex"),
        enableJsonResponse: true,
      });
      mcp.setRequestHandler(ListToolsRequestSchema, async () => {
        Deferred.doneUnsafe(this.client, Effect.succeed(true));
        return {
          tools: tools.map((t) => ({
            name: t.name,
            ...(t.description === undefined ? {} : { description: t.description }),
            inputSchema: t.inputSchema as { type: "object"; [k: string]: unknown },
          })),
        };
      });
      mcp.setRequestHandler(CallToolRequestSchema, async (request) => {
        const name = request.params.name;
        const tool = tools.find((t) => t.name === name);
        if (!tool) {
          const hint =
            tools.some((t) => t.name === "execute") && this.activeTools.has("execute")
              ? '. If this is a Code Mode tool, call "execute" and use search(...) to look up its JS path under tools.*.'
              : "";
          return errorResult(`Unknown OpenCode tool: ${name}${hint}`);
        }
        const input = stripToolSummary(request.params.arguments ?? {});
        if (!this.activeTools.has(name)) {
          pending.abandon(name, input);
          return errorResult(TOOL_REMOVED_TEXT);
        }
        const validate = validators.get(name);
        if (validate && !validate(input)) {
          const detail = ajv.errorsText(validate.errors);
          log?.(`invalid input for ${name}: ${detail}`);
          pending.abandon(name, input);
          const sig = toolSignature(tool);
          const hint = sig === name ? "" : `. Expected arguments: ${sig}`;
          return errorResult(`Invalid input for OpenCode tool ${name}: ${detail}${hint}`);
        }
        const outcome = await pending.claim(name, input);
        return {
          content: [
            { type: "text" as const, text: outcome.text },
            ...(outcome.images ?? []).map((i) => ({ type: "image" as const, data: i.data, mimeType: i.mimeType })),
          ],
          ...(outcome.isError ? { isError: true } : {}),
        };
      });
      return { mcp, transport };
    };

    this.acquireTransport = Effect.acquireRelease(
      Effect.sync(makePair),
      ({ mcp }) => Effect.ignore(Effect.tryPromise(() => mcp.close())),
    ).pipe(Effect.flatMap(({ mcp, transport }) =>
      Effect.tryPromise({
        try: () => mcp.connect(transport),
        catch: (error) => error instanceof Error ? error : new Error(String(error)),
      }).pipe(Effect.as(transport)),
    ));
  }

  setActiveTools(names: ReadonlySet<string>): void {
    this.activeTools = new Set(names);
  }

  static readonly acquire = Effect.fn("McpBridge.acquire")(function* (opts: BridgeOptions) {
    const bridge = new McpBridge(opts);
    const current = yield* ScopedRef.fromAcquire(bridge.acquireTransport);
    const http = yield* Effect.acquireRelease(
      Effect.sync(() => createServer((req, res) => { void bridge.handle(req, res, current); })),
      closeHttp,
    );
    yield* Effect.addFinalizer(() => Effect.sync(() => {
      bridge.closed = true;
      Deferred.doneUnsafe(bridge.client, Effect.succeed(false));
      opts.pending.rejectAll(CANCELLED_TEXT);
    }));
    bridge.url = yield* Effect.uninterruptible(listen(http));
    return bridge;
  });

  private async readBody(req: IncomingMessage): Promise<string> {
    const chunks: Buffer[] = [];
    for await (const chunk of req) chunks.push(chunk as Buffer);
    return Buffer.concat(chunks).toString("utf8");
  }

  private async handle(
    req: IncomingMessage,
    res: ServerResponse,
    current: ScopedRef.ScopedRef<StreamableHTTPServerTransport>,
  ): Promise<void> {
    if (!tokenMatches(req.headers.authorization, this.token)) {
      res.writeHead(401, { "Content-Type": "text/plain" }).end("Unauthorized");
      return;
    }
    try {
      let parsed: unknown;
      if (req.method === "POST") {
        try {
          parsed = JSON.parse(await this.readBody(req));
        } catch {
          res.writeHead(400, { "Content-Type": "text/plain" }).end("Invalid JSON");
          return;
        }
        const messages = Array.isArray(parsed) ? parsed : [parsed];
        if (this.closed) return;
        if (messages.some((m) => isInitializeRequest(m)) && ScopedRef.getUnsafe(current).sessionId !== undefined) {
          await Effect.runPromise(ScopedRef.set(current, this.acquireTransport));
          this.opts.log?.("MCP client re-initialized; replaced transport");
        }
      }
      await ScopedRef.getUnsafe(current).handleRequest(req, res, parsed);
    } catch (error) {
      this.opts.log?.(`bridge request failed: ${error instanceof Error ? error.message : String(error)}`);
      if (!res.headersSent) res.writeHead(500).end();
    }
  }

  readonly awaitClient = Effect.fnUntraced(function* (this: McpBridge, timeoutMs: number) {
    if (this.closed) return false;
    if (yield* Deferred.isDone(this.client)) return true;
    return yield* Deferred.await(this.client).pipe(
      Effect.timeoutOrElse({ duration: timeoutMs, orElse: () => Effect.succeed(false) }),
    );
  });

}
