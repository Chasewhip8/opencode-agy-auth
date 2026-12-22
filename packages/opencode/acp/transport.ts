import { type ChildProcessWithoutNullStreams, spawn } from "node:child_process";
import { PassThrough } from "node:stream";
import { Deferred, Effect, Option } from "effect";
import { AGY_API_KEY_ENV, AGY_API_KEY_OVERRIDE_ENV, AGY_SPAWN_ARGS, BRIDGE_TOKEN_ENV } from "../constants";
import { type AgyDebugLog, createAgyDebugLog } from "./debug";
import { JsonRpcConnection } from "./rpc";

export interface AgySpawnOptions {
  binaryPath: string;
  args?: readonly string[];
  cwd: string;
  env: NodeJS.ProcessEnv;
}

export interface AgyExit {
  code: number | null;
  signal: string | null;
  stderrTail: string;
}

const STDERR_LIMIT = 4096;
const KILL_GRACE_MS = 2000;

function captureStderr(child: ChildProcessWithoutNullStreams, debug: AgyDebugLog | undefined) {
  let tail = "";
  let partialLine: string | undefined = "";
  const logLine = () => {
    debug?.("stderr", partialLine?.trimEnd() ?? "[long line omitted]");
    partialLine = "";
  };
  child.stderr.setEncoding("utf8");
  child.stderr.on("data", (chunk: string) => {
    tail = (tail + chunk).slice(-STDERR_LIMIT);
    if (!debug) return;
    // A secret can span chunks, so redact whole lines or omit them.
    const lines = chunk.split("\n");
    for (const [i, line] of lines.entries()) {
      if (partialLine !== undefined) {
        partialLine = partialLine.length + line.length > STDERR_LIMIT ? undefined : partialLine + line;
      }
      if (i < lines.length - 1) logLine();
    }
  });
  child.once("close", () => {
    if (partialLine !== "") logLine();
  });
  return () => tail;
}

const stopChild = Effect.fnUntraced(function* (
  child: ChildProcessWithoutNullStreams,
  exited: Deferred.Deferred<AgyExit>,
) {
  for (const signal of ["SIGTERM", "SIGKILL"] as const) {
    if (Deferred.isDoneUnsafe(exited)) return;
    child.kill(signal);
    // Even an interrupted startup must wait for exit or escalate to SIGKILL.
    const exit = yield* Effect.timeoutOption(Deferred.await(exited), KILL_GRACE_MS);
    if (Option.isSome(exit)) return;
  }
  // A descendant can hold inherited descriptors open after the agent itself died.
  child.stdin.destroy();
  child.stdout.destroy();
  child.stderr.destroy();
  child.unref();
});

export const acquireTransport = Effect.fnUntraced(function* ({
  binaryPath,
  args = AGY_SPAWN_ARGS,
  cwd,
  env,
}: AgySpawnOptions) {
  const exited = yield* Deferred.make<AgyExit>();
  const child = yield* Effect.acquireRelease(
    Effect.try({
      try: () =>
        spawn(binaryPath, [...args], {
          cwd,
          env,
          stdio: ["pipe", "pipe", "pipe"],
          shell: false,
          windowsHide: true,
        }),
      catch: (err) => (err instanceof Error ? err : new Error(String(err))),
    }),
    (child) => stopChild(child, exited),
  );
  const debug = createAgyDebugLog(env, [env[BRIDGE_TOKEN_ENV], env[AGY_API_KEY_ENV], env[AGY_API_KEY_OVERRIDE_ENV]]);
  debug?.("spawn", `pid=${child.pid ?? "none"} binary=${binaryPath} args=${JSON.stringify(args)} cwd=${cwd}`);
  const stderrTail = captureStderr(child, debug);

  // Wait for child.close rather than stdout EOF so pending requests see stderr and the exit code.
  const input = new PassThrough();
  child.stdout.pipe(input, { end: false });
  // Queued writes can emit EPIPE after the connection removes its listeners.
  child.stdin.on("error", () => {});
  const conn = new JsonRpcConnection(
    input,
    child.stdin,
    debug ? (direction, line) => debug(direction === "out" ? "rpc>" : "rpc<", line) : undefined,
  );
  child.once("error", (err) => {
    debug?.("error", err.message);
    Deferred.doneUnsafe(exited, Effect.succeed({ code: null, signal: null, stderrTail: stderrTail() }));
    conn.close(err);
  });
  child.once("close", (code, signal) => {
    debug?.("exit", `code=${code ?? "null"} signal=${signal ?? "none"}`);
    const detail = stderrTail().trim();
    Deferred.doneUnsafe(exited, Effect.succeed({ code, signal, stderrTail: stderrTail() }));
    conn.close(
      new Error(`agy acp exited (code ${code ?? "null"}, signal ${signal ?? "none"})${detail ? `: ${detail}` : ""}`),
    );
  });
  yield* Effect.addFinalizer(() => Effect.sync(() => conn.close()));
  return { conn, exited: Effect.runPromise(Deferred.await(exited)) };
});
