import type { LanguageModelV3, LanguageModelV3CallOptions, LanguageModelV3StreamPart } from "@ai-sdk/provider";
import { Cause, Effect, Exit } from "effect";
import { AGY_ACP_PROVIDER_ID, SIDE_POOL_KEY } from "../constants";
import { toStreamError } from "../errors";
import type { CatalogModel } from "../provider/variants";
import type { SessionDependencies } from "../session/live";
import { acquireKeyLock } from "../session/lock";
import { collect, Output } from "./output";
import { runPrimary } from "./primary";
import { type ModelRequest, prepareCall } from "./request";
import { runSide } from "./side";

export class AgyLanguageModel implements LanguageModelV3 {
  readonly specificationVersion = "v3" as const;
  readonly provider = AGY_ACP_PROVIDER_ID;
  readonly supportedUrls = {};

  constructor(
    readonly modelId: string,
    private readonly deps: SessionDependencies,
    private readonly catalogModel?: CatalogModel,
  ) {}

  async doStream(options: LanguageModelV3CallOptions) {
    const { warnings, ctx } = prepareCall(options);
    const { abortSignal: signal, prompt } = options;
    const { deps, modelId, catalogModel } = this;
    const primary = ctx.role === "primary";
    const sessionId = primary ? ctx.key : ctx.sourceSessionId;
    let output: Output;

    const run = Effect.gen(function* () {
      yield* acquireKeyLock(deps.pool, primary ? ctx.key : SIDE_POOL_KEY);
      const auth = yield* deps.auth();
      if (signal?.aborted) return yield* Effect.interrupt;
      const cwd = sessionId ? yield* resolveSessionCwd(deps, sessionId) : deps.cwd;
      const request: ModelRequest = {
        modelId,
        deps,
        prompt,
        signal,
        auth,
        cwd,
        output,
        report: (model, size) => deps.onContextLimit?.(model, size, auth),
      };
      if (primary) yield* runPrimary(request, ctx, catalogModel);
      else yield* runSide(request, ctx);
    }).pipe(Effect.scoped);

    const stream = new ReadableStream<LanguageModelV3StreamPart>({
      start(controller) {
        output = new Output(controller);
        output.emit({ type: "stream-start", warnings });
        if (signal?.aborted) {
          output.error(signal.reason);
          output.close();
          return;
        }
        Effect.runCallback(run, {
          signal,
          onExit(exit) {
            if (Exit.isFailure(exit)) {
              output.error(
                Cause.hasInterruptsOnly(exit.cause)
                  ? signal?.reason
                  : toStreamError(Cause.squash(exit.cause), deps.now?.()),
              );
            }
            output.close();
          },
        });
      },
      cancel() {
        // Reader cancellation detaches; only an abort signal interrupts the step.
        output.detach();
      },
    });
    return { stream };
  }

  async doGenerate(options: LanguageModelV3CallOptions) {
    return collect((await this.doStream(options)).stream);
  }
}

function resolveSessionCwd({ resolveCwd, cwd, log }: SessionDependencies, sessionID: string) {
  if (!resolveCwd) return Effect.succeed(cwd);
  return resolveCwd(sessionID).pipe(
    Effect.map((resolved) => resolved || cwd),
    Effect.orElseSucceed((error) => {
      log("warn", `agy-acp: could not resolve session cwd: ${error.message}`);
      return cwd;
    }),
  );
}
