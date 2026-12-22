# Antigravity CLI for OpenCode

This fork of [anthonyhaussman/opencode-agy-auth](https://github.com/anthonyhaussman/opencode-agy-auth) provides one local OpenCode provider, `google-agy-acp`. It uses the native Effect plugin API and runs `agy acp` over stdio. OpenCode owns sessions, tools and permission decisions. The Antigravity CLI owns Google sign-in and model requests.

## Install from this checkout

Use OpenCode 2.6.6, `agy` 1.5.10 or newer, and the Bun version pinned in `package.json`. This fork is not published to npm.

```sh
bun install --frozen-lockfile --ignore-scripts
bun run build
agy --version
```

Point OpenCode at the **directory**, not just the JavaScript entry point. Keep `dist/`, `agy-plugin/` and `package.json` together. Do not load the upstream provider alongside this fork.

```json
{
  "plugins": ["file:///absolute/path/to/opencode-agy-auth"]
}
```

If the service cannot find `agy` on `PATH`, set `OPENCODE_AGY_PATH` to its absolute path in the service environment. Remote workspaces are not supported.

1. For a personal or Workspace Google account, run `agy login` in a terminal. The plugin does not read or refresh OAuth tokens.
2. Use `/connect` or `opencode auth login google-agy-acp` and choose **Antigravity CLI (ACP)**. You can also use a Gemini API key, stored by OpenCode and passed to the CLI as `GEMINI_API_KEY`, or Vertex AI with Application Default Credentials.
3. Choose a model in `/models`. The catalog comes from `agy models` and is updated when ACP reports a different inventory. Transient discovery failures retain the last successful inventory for that connection.

## Thinking levels and session reuse

When the CLI advertises `gemini-4-neon-high` and `gemini-4-neon-xhigh`, OpenCode shows one `google-agy-acp/gemini-4-neon` with `high` and `xhigh` variants. The same rule applies to Gemini and Claude IDs ending in `low`, `medium`, `high` or `xhigh`. Only advertised levels are selectable. The default is `high`, then `medium`, then the lowest level available. A real unsuffixed ID takes precedence.

Changing levels sends `session/set_model` on the existing conversation. The plugin reuses a checkpoint only when the account, working directory, instructions, tools and message history are compatible. Edited histories can require a fresh session. Tip forks and compaction can use ACP `session/fork` when supported. Speculative cache warming defaults to off: an independent fork gets a different conversation ID. Actual cache hits are determined by the provider.

OpenCode stores checkpoints by session and catalogs by account under the stable plugin ID `google-agy`. On upgrade the plugin imports unexpired 1.6.1 `sessions.json` records once, without modifying the original file or overwriting existing checkpoints. Inactive CLI processes exit after five minutes. Reloads have a short handover window so a replacement plugin can adopt warm processes.

## Local effects and permissions

- The first request installs `opencode-bridge` in agy's global plugin registry (`~/.gemini/config/plugins/`). The installer builds a private copy under the OpenCode data directory, so the checkout or package can be read-only. Use the same version of this plugin in all OpenCode instances. Remove the OpenCode plugin before running `agy plugin uninstall opencode-bridge` to prevent reinstallation.
- The bridge listens on loopback with a per-process token. File reads, edits and commands go through OpenCode permission rules, not agy's built-in `read_file`, `write_file` or `run_command`. The bridge rejects unknown or removed tools. The CLI's tool-schema cache at `~/.gemini/antigravity-cli/mcp/opencode-bridge_bridge/` is shared between sessions.
- agy times out MCP calls at 180 seconds. After 170 seconds the bridge reports that a tool is still running and delivers its result with the next message. Lower this using the `toolTimeout` provider request option or `OPENCODE_AGY_TOOL_TIMEOUT_MS` (milliseconds, clamped to 1,000–170,000).
- `AGY_ACP_DEBUG=1` logs ACP traffic, **including prompts and tool output**. Keep it off unless debugging. `AGY_ACP_DEBUG_FILE` overrides the default `$XDG_DATA_HOME/opencode/agy-acp/debug.log`.

## Verification

Use Node 24 or 26 for Vitest and the smoke scripts. Run the package scripts with `bun run`, not Bun's built-in test runner.

```sh
bun run typecheck
bun run test:coverage
bun run build
bun run smoke:node-import
OPENCODE_BIN=/path/to/opencode bun run smoke:opencode
```

The last check starts a real OpenCode server twice with a temporary home, a synthetic account and a fake CLI. It checks four concurrent locations, all thinking levels, delta-only prompts, usage reporting and restart recovery. It does not need a Google login. Separately, `test/acp/live.test.ts` is opt-in only: `AGY_ACP_LIVE=1` uses real credentials, installs the global bridge and can incur charges.
