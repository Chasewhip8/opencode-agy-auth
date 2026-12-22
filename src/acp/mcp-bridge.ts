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
  callId: string;
  toolName: string;
  input: unknown;
}

export type ToolImage = { data: string; mimeType: string };
export type ToolOutcome = { text: string; isError: boolean; images?: ToolImage[] };
type LateResult = { callId: string; outcome: ToolOutcome };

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

  expect(call: BridgeCall): void {
    this.entries.set(call.callId, {
      kind: "expected",
      callId: call.callId,
      toolName: call.toolName,
      canon: canonical(stripToolSummary(call.input)),
    });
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
    return Effect.runPromise(wait.pipe(Effect.timeoutOrElse({
      duration: ms,
      orElse: () => {
        this.routeLate(waiting);
        return Effect.succeed({ text: STILL_RUNNING_TEXT, isError: false });
      },
    })));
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
