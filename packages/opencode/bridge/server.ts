import { randomBytes, timingSafeEqual } from "node:crypto";
import { createServer, type Server as HttpServer, type IncomingMessage, type ServerResponse } from "node:http";
import { Server } from "@modelcontextprotocol/sdk/server/index.js";
import { StreamableHTTPServerTransport } from "@modelcontextprotocol/sdk/server/streamableHttp.js";
import { CallToolRequestSchema, isInitializeRequest, ListToolsRequestSchema } from "@modelcontextprotocol/sdk/types.js";
import { Ajv, type ValidateFunction } from "ajv";
import { Deferred, Effect, ScopedRef } from "effect";
import { AGY_PLUGIN_NAME, CANCELLED_TEXT, TOOL_REMOVED_TEXT } from "../constants";
import type { PendingTools } from "./pending";
import { type BridgeCall, stripToolSummary } from "./permission";
import { toolSignature } from "./signature";

export interface BridgeToolDef {
  name: string;
  description?: string;
  inputSchema: Record<string, unknown>;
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
  private readonly ajv = new Ajv({ strict: false, allErrors: true });
  private readonly validators = new Map<string, ValidateFunction>();
  private closed = false;
  private activeTools: ReadonlySet<string>;
  readonly token = randomBytes(32).toString("hex");
  url = "";

  private constructor(private readonly opts: BridgeOptions) {
    const { tools, log } = opts;
    this.activeTools = new Set(tools.map((tool) => tool.name));
    for (const tool of tools) {
      try {
        const { $schema: _ignored, ...schema } = tool.inputSchema;
        this.validators.set(tool.name, this.ajv.compile(schema));
      } catch (error) {
        log?.(
          `schema for tool ${tool.name} could not be compiled, accepting any input: ${
            error instanceof Error ? error.message : String(error)
          }`,
        );
      }
    }
  }

  setActiveTools(names: ReadonlySet<string>): void {
    this.activeTools = new Set(names);
  }

  accepts({ toolName, input }: BridgeCall): boolean {
    const validate = this.validators.get(toolName);
    return this.opts.tools.some((tool) => tool.name === toolName) && (!validate || !!validate(input));
  }

  isActive(name: string): boolean {
    return this.activeTools.has(name);
  }

  private listTools() {
    Deferred.doneUnsafe(this.client, Effect.succeed(true));
    return {
      tools: this.opts.tools.map(({ name, description, inputSchema }) => ({
        name,
        ...(description !== undefined && { description }),
        inputSchema: inputSchema as { type: "object"; [k: string]: unknown },
      })),
    };
  }

  private async callTool(name: string, args: unknown) {
    const { tools, pending, log } = this.opts;
    const tool = tools.find((t) => t.name === name);
    if (!tool) {
      const hint =
        tools.some((t) => t.name === "execute") && this.activeTools.has("execute")
          ? '. If this is a Code Mode tool, call "execute" and use search(...) to look up its JS path under tools.*.'
          : "";
      return errorResult(`Unknown OpenCode tool: ${name}${hint}`);
    }

    const input = stripToolSummary(args ?? {});
    if (!this.activeTools.has(name)) {
      pending.abandon(name, input);
      return errorResult(TOOL_REMOVED_TEXT);
    }
    const validate = this.validators.get(name);
    if (validate && !validate(input)) {
      const detail = this.ajv.errorsText(validate.errors);
      log?.(`invalid input for ${name}: ${detail}`);
      pending.abandon(name, input);
      const signature = toolSignature(tool);
      const hint = signature === name ? "" : `. Expected arguments: ${signature}`;
      return errorResult(`Invalid input for OpenCode tool ${name}: ${detail}${hint}`);
    }

    const outcome = await pending.claim(name, input);
    return {
      content: [
        { type: "text" as const, text: outcome.text },
        ...(outcome.images ?? []).map((image) => ({ type: "image" as const, ...image })),
      ],
      ...(outcome.isError && { isError: true }),
    };
  }

  private readonly acquireTransport = Effect.gen({ self: this }, function* () {
    const mcp = yield* Effect.acquireRelease(
      Effect.sync(() => new Server({ name: AGY_PLUGIN_NAME, version: "1.0.0" }, { capabilities: { tools: {} } })),
      (server) => Effect.ignore(Effect.tryPromise(() => server.close())),
    );
    mcp.setRequestHandler(ListToolsRequestSchema, () => this.listTools());
    mcp.setRequestHandler(CallToolRequestSchema, ({ params }) => this.callTool(params.name, params.arguments));
    const transport = new StreamableHTTPServerTransport({
      sessionIdGenerator: () => randomBytes(16).toString("hex"),
      enableJsonResponse: true,
    });
    yield* Effect.tryPromise({
      try: () => mcp.connect(transport),
      catch: (error) => (error instanceof Error ? error : new Error(String(error))),
    });
    return transport;
  });

  static readonly acquire = Effect.fn("McpBridge.acquire")(function* (opts: BridgeOptions) {
    const bridge = new McpBridge(opts);
    const current = yield* ScopedRef.fromAcquire(bridge.acquireTransport);
    const http = yield* Effect.acquireRelease(
      Effect.sync(() =>
        createServer((req, res) => {
          void bridge.handle(req, res, current);
        }),
      ),
      closeHttp,
    );
    yield* Effect.addFinalizer(() =>
      Effect.sync(() => {
        bridge.closed = true;
        Deferred.doneUnsafe(bridge.client, Effect.succeed(false));
        opts.pending.rejectAll(CANCELLED_TEXT);
      }),
    );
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
