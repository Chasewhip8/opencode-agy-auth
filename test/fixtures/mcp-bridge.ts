import { Effect, Exit, Scope } from "effect";
import { onTestFinished } from "vitest";
import { McpBridge } from "../../packages/opencode/bridge/server";

export async function startBridge(options: Parameters<typeof McpBridge.acquire>[0]) {
  const scope = Scope.makeUnsafe();
  const close = () => Effect.runPromise(Scope.close(scope, Exit.void));
  onTestFinished(close);
  const bridge = await Effect.runPromise(Scope.provide(McpBridge.acquire(options), scope));
  return { bridge, close };
}
