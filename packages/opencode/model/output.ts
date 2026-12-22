import type {
  LanguageModelV3Content,
  LanguageModelV3FinishReason,
  LanguageModelV3GenerateResult,
  LanguageModelV3StreamPart as Part,
  SharedV3Warning,
} from "@ai-sdk/provider";
import { mapUsage } from "./stream";

export class Output {
  closed = false;
  onCancel: (() => void) | undefined;

  constructor(private readonly controller: ReadableStreamDefaultController<Part>) {}

  emit(...parts: Part[]): void {
    if (this.closed) return;
    for (const part of parts) this.controller.enqueue(part);
  }

  error(error: unknown): void {
    this.emit({ type: "error", error });
  }

  detach(): void {
    this.closed = true;
    this.onCancel?.();
  }

  close(): void {
    if (this.closed) return;
    this.closed = true;
    this.controller.close();
  }
}

export async function collect(stream: ReadableStream<Part>): Promise<LanguageModelV3GenerateResult> {
  const content: LanguageModelV3Content[] = [];
  const open = new Map<string, { text: string }>();
  let warnings: SharedV3Warning[] = [];
  let finishReason: LanguageModelV3FinishReason = { unified: "other", raw: undefined };
  let usage = mapUsage();
  const reader = stream.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    switch (value.type) {
      case "stream-start":
        warnings = value.warnings;
        break;
      case "text-start":
      case "reasoning-start": {
        const entry = {
          type: value.type === "text-start" ? "text" : "reasoning",
          text: "",
        } satisfies LanguageModelV3Content;
        content.push(entry);
        open.set(value.id, entry);
        break;
      }
      case "text-delta":
      case "reasoning-delta":
        open.get(value.id)!.text += value.delta;
        break;
      case "tool-call":
      case "tool-result":
        content.push(value);
        break;
      case "error":
        throw value.error;
      case "finish":
        finishReason = value.finishReason;
        usage = value.usage;
        break;
      default:
        break;
    }
  }
  return { content, finishReason, usage, warnings };
}
