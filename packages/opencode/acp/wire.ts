import { Effect, Option, Schema } from "effect";

// Drop malformed fields individually so valid token counts and tool updates survive.
const optional = <S extends Schema.Constraint>(schema: S) =>
  Schema.optionalKey(Schema.catchDecoding<S>(() => Effect.succeed(Option.none()))(schema));

const tokenCount = Schema.mutableKey(optional(Schema.Number));
const Usage = Schema.Struct({
  inputTokens: tokenCount,
  outputTokens: tokenCount,
  cachedReadTokens: tokenCount,
  cachedWriteTokens: tokenCount,
  thoughtTokens: tokenCount,
  totalTokens: tokenCount,
});
export type AcpUsage = typeof Usage.Type;

const Prompt = Schema.Struct({
  stopReason: Schema.Literals(["end_turn", "max_tokens", "max_turn_requests", "refusal", "cancelled"]),
  usage: optional(Usage),
});
export type PromptResult = typeof Prompt.Type;
export const decodePrompt = Schema.decodeUnknownEffect(Prompt);

const ToolCall = Schema.Struct({
  toolCallId: Schema.String,
  name: optional(Schema.String),
  title: optional(Schema.String),
  kind: optional(Schema.String),
  status: optional(Schema.Literals(["pending", "in_progress", "completed", "failed"])),
  rawInput: Schema.optionalKey(Schema.Unknown),
  rawOutput: Schema.optionalKey(Schema.Unknown),
  content: optional(
    Schema.mutable(
      Schema.Array(
        Schema.Struct({
          type: Schema.Literal("content"),
          content: Schema.Struct({ type: Schema.Literal("text"), text: Schema.String }),
        }),
      ),
    ),
  ),
});
export type AcpToolCall = typeof ToolCall.Type;

const PermissionOption = Schema.Struct({
  optionId: Schema.String,
  name: optional(Schema.String),
  kind: Schema.Literals(["allow_once", "allow_always", "reject_once", "reject_always"]),
});
export type AcpPermissionOption = typeof PermissionOption.Type;
const PermissionRequest = Schema.Struct({
  sessionId: Schema.String,
  toolCall: ToolCall,
  options: Schema.mutable(Schema.Array(PermissionOption)),
});
export type AcpPermissionRequest = typeof PermissionRequest.Type;
export const decodePermission = Schema.decodeUnknownOption(PermissionRequest);

export type AcpPermissionResponse = {
  outcome: { outcome: "selected"; optionId: string } | { outcome: "cancelled" };
};

const Chunk = Schema.Struct({ type: Schema.String, text: optional(Schema.String) });
const Update = Schema.Union([
  Schema.Struct({ sessionUpdate: Schema.Literal("agent_message_chunk"), content: Chunk }),
  Schema.Struct({ sessionUpdate: Schema.Literal("agent_thought_chunk"), content: Chunk }),
  Schema.Struct({ sessionUpdate: Schema.Literal("tool_call"), ...ToolCall.fields }),
  Schema.Struct({ sessionUpdate: Schema.Literal("tool_call_update"), ...ToolCall.fields }),
  Schema.Struct({
    sessionUpdate: Schema.Literal("usage_update"),
    used: Schema.Number,
    size: Schema.Number,
    _meta: optional(Schema.Struct({ antigravity: optional(Schema.Struct({ turnUsage: optional(Usage) })) })),
  }),
  Schema.Struct({ sessionUpdate: Schema.Literal("session_info_update"), title: optional(Schema.String) }),
  Schema.Struct({
    sessionUpdate: Schema.Literal("available_commands_update"),
    availableCommands: optional(Schema.mutable(Schema.Array(Schema.Unknown))),
  }),
  Schema.Struct({ sessionUpdate: Schema.Literal("current_mode_update"), currentModeId: optional(Schema.String) }),
  Schema.Struct({
    sessionUpdate: Schema.Literal("plan"),
    entries: optional(Schema.mutable(Schema.Array(Schema.Unknown))),
  }),
]);
export type AcpSessionUpdate = typeof Update.Type;
export const decodeUpdate = Schema.decodeUnknownOption(Schema.Struct({ sessionId: Schema.String, update: Update }));

const PromptCapabilities = Schema.Struct({
  image: optional(Schema.Boolean),
  audio: optional(Schema.Boolean),
  embeddedContext: optional(Schema.Boolean),
});
export type AcpPromptCapabilities = typeof PromptCapabilities.Type;

export type AcpContentBlock =
  | { type: "text"; text: string }
  | { type: "image"; data: string; mimeType: string }
  | { type: "audio"; data: string; mimeType: string }
  | { type: "resource"; resource: { uri: string; mimeType: string; blob: string } };

function mediaNote(kind: string, mimeType: string): AcpContentBlock {
  return { type: "text", text: `[${kind} omitted: ${mimeType} not supported by this agy version]` };
}

export function fitPromptBlocks(blocks: AcpContentBlock[], caps: AcpPromptCapabilities | undefined): AcpContentBlock[] {
  return blocks.map((block) => {
    // Older agy versions accepted images before advertising prompt capabilities.
    if (block.type === "image" && caps?.image === false) return mediaNote("image", block.mimeType);
    if (block.type === "audio" && caps?.audio !== true) return mediaNote("audio", block.mimeType);
    if (block.type === "resource" && caps?.embeddedContext !== true) return mediaNote("file", block.resource.mimeType);
    return block;
  });
}

const extensions = Schema.Record(Schema.String, Schema.Unknown);
const extensible = <const Fields extends Schema.Struct.Fields>(fields: Fields) =>
  Schema.StructWithRest(Schema.Struct(fields), [extensions]);
const capability = optional(extensions);
const Initialize = extensible({
  protocolVersion: optional(Schema.Number),
  agentCapabilities: optional(
    extensible({
      loadSession: optional(Schema.Boolean),
      promptCapabilities: optional(PromptCapabilities),
      sessionCapabilities: optional(extensible({ fork: capability, resume: capability, close: capability })),
    }),
  ),
  authMethods: optional(
    Schema.mutable(Schema.Array(Schema.Struct({ id: Schema.String, name: optional(Schema.String) }))),
  ),
});
export type AcpInitializeResult = typeof Initialize.Type;
export const decodeInitialize = Schema.decodeUnknownEffect(Initialize);

const Model = Schema.Struct({
  modelId: Schema.String,
  name: optional(Schema.String),
  contextLimit: optional(Schema.Number),
});
export type AcpModelInfo = typeof Model.Type;

export const hasSessionId = Schema.is(Schema.Struct({ sessionId: Schema.NonEmptyString }));
export const decodeSelections = Schema.decodeUnknownEffect(
  Schema.Struct({
    models: optional(
      Schema.Struct({
        currentModelId: optional(Schema.String),
        availableModels: optional(Schema.mutable(Schema.Array(Model))),
      }),
    ),
    modes: optional(Schema.Struct({ currentModeId: optional(Schema.String) })),
    configOptions: optional(
      Schema.Array(
        Schema.Struct({
          id: optional(Schema.String),
          currentValue: optional(Schema.String),
        }),
      ),
    ),
  }),
);
