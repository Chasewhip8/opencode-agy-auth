import os from "node:os";
import path from "node:path";

export const AGY_ACP_PROVIDER_ID = "google-agy-acp";
export const AGY_ACP_PROVIDER_NAME = "Antigravity CLI (ACP)";
export const MIN_AGY_VERSION = "1.5.10";

export const STARTUP_TIMEOUT_MS = 60_000;
export const HANDOVER_TIMEOUT_MS = 10_000;
export const RPC_CONTROL_TIMEOUT_MS = 30_000;
export const SESSION_CLOSE_TIMEOUT_MS = 5_000;
export const IDLE_TIMEOUT_MS = 300_000;
// Used only when agy omits exact per-round cache usage.
export const PROMPT_CACHE_TTL_MS = 300_000;
export const MODELS_STARTUP_WAIT_MS = 10_000;
export const MODELS_EXEC_TIMEOUT_MS = 30_000;
export const BRIDGE_CONNECT_TIMEOUT_MS = 10_000;
export const CANCEL_SETTLE_TIMEOUT_MS = 10_000;

// Leave time to return a pending reply before agy's fixed MCP deadline.
const AGY_MCP_DEADLINE_MS = 180_000;
export const MCP_SOFT_TIMEOUT_MS = AGY_MCP_DEADLINE_MS - 10_000;
export const AGY_TOOL_TIMEOUT_ENV = "OPENCODE_AGY_TOOL_TIMEOUT_MS";
export const MIN_TOOL_TIMEOUT_MS = 1_000;

// agy truncates the tail at ~192 KB including its wrapper and the compaction template.
export const MAX_PROMPT_BYTES = 160_000;

export const AGY_PLUGIN_NAME = "opencode-bridge";
export const AGY_AGENT_NAME = "opencode";
export const AGY_SIDE_AGENT_NAME = "opencode-side";
export const BRIDGE_SERVER_KEY = "bridge";
export const BRIDGE_SERVER_NAME = `${AGY_PLUGIN_NAME}_${BRIDGE_SERVER_KEY}`;
export const BRIDGE_TOOL_NAME = "call_mcp_tool";

export const ALLOWED_BUILTINS: ReadonlySet<string> = new Set(["list_resources", "read_resource", "manage_task"]);

export const AGY_SPAWN_ARGS = ["acp", "--agent", AGY_AGENT_NAME] as const;
export const AGY_SIDE_SPAWN_ARGS = ["acp", "--agent", AGY_SIDE_AGENT_NAME] as const;
export const SIDE_POOL_KEY = "\0side";

export const BRIDGE_URL_ENV = "AGY_ACP_BRIDGE_URL";
export const BRIDGE_TOKEN_ENV = "AGY_ACP_BRIDGE_TOKEN";
export const AGY_API_KEY_ENV = "GEMINI_API_KEY";
export const AGY_API_KEY_OVERRIDE_ENV = "GOOGLE_API_KEY";
export const AGY_ADC_ENV = "AGY_ADC_AUTH";

export const MODE_CONFIG_ID = "mode";

export const STILL_RUNNING_TEXT =
  "Still running in OpenCode (waiting on execution or user permission); the result will be sent with the next message.";
export const CANCELLED_TEXT = "Cancelled by user";
export const TOOL_REMOVED_TEXT = "This tool is no longer available.";

export const SESSION_HEADER = "x-opencode-session-id";
export const KIND_HEADER = "x-opencode-request-kind";
export const FORK_HEADER = "x-opencode-agy-fork-source";

export function agyAcpDataDir(
  env: NodeJS.ProcessEnv = process.env,
  platform: NodeJS.Platform = process.platform,
): string {
  const base =
    platform === "win32"
      ? env.XDG_DATA_HOME ||
        env.LOCALAPPDATA ||
        path.join(env.USERPROFILE || env.HOME || os.homedir(), ".local", "share")
      : env.XDG_DATA_HOME || path.join(env.HOME || os.homedir(), ".local/share");
  return path.join(base, "opencode", "agy-acp");
}
