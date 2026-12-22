# Antigravity CLI for OpenCode

Connect OpenCode to a local `agy` installation through `google-agy-acp`. OpenCode runs tools and checks permissions. The CLI handles Google sign-in and model requests. This fork of [anthonyhaussman/opencode-agy-auth](https://github.com/anthonyhaussman/opencode-agy-auth) is not published to npm.

## Install from this checkout

Use OpenCode 2.6.6, `agy` 1.5.10 or newer, and the Bun version in `package.json`. Remote workspaces aren't supported.

```sh
bun install --frozen-lockfile --ignore-scripts
bun run build
agy --version
```

In `opencode.json`, point `plugins` at the directory containing `dist/`, `agy-plugin/` and `package.json`. Replace any upstream entry.

```json
{
  "plugins": ["file:///absolute/path/to/opencode-agy-auth"]
}
```

If OpenCode can't find `agy`, set `OPENCODE_AGY_PATH` to its absolute path in the service environment.

1. For personal or Workspace accounts, run `agy login` in a terminal. OAuth tokens stay with `agy`.
2. Choose **Antigravity CLI (ACP)** in `/connect`, or run `opencode auth login google-agy-acp`. Alternatives are a Gemini API key (stored by OpenCode, passed as `GEMINI_API_KEY`) or Vertex AI with Application Default Credentials.
3. Open `/models`. Gemini and Claude thinking levels appear as variants, for example `google-agy-acp/gemini-4-neon#high`. The default is `high` when available, then `medium`, then the lowest available level.

Changing levels keeps the conversation. Changing accounts, tools, instructions, directories or earlier messages can require replay. Upgrades import eligible 1.6.1 checkpoints without changing the original `sessions.json`. The provider determines cache hits.

## Local changes

- First use installs `opencode-bridge` globally for `agy`. All OpenCode instances share that installation; use the same build in each. Remove the OpenCode plugin before running `agy plugin uninstall opencode-bridge`.
- The bridge listens on loopback with a per-process token. The CLI shares its tool-schema cache across sessions. Files and commands still go through OpenCode permissions.
- For a tool running longer than 170 seconds, the bridge returns a pending reply and sends the result with the next message. Set `toolTimeout` on the provider request body or `OPENCODE_AGY_TOOL_TIMEOUT_MS` to shorten the wait (1,000–170,000 ms).
- `AGY_ACP_DEBUG=1` records **prompts and tool output**. `AGY_ACP_DEBUG_FILE` overrides `$XDG_DATA_HOME/opencode/agy-acp/debug.log`.

## Verification

Use Node 24 or 26 with Bun's package scripts:

```sh
bun run typecheck
bun run test:coverage
bun run build
bun run smoke:node-import
OPENCODE_BIN=/path/to/opencode bun run smoke:opencode
```

The OpenCode smoke test uses a temporary home and a fake CLI. Only `AGY_ACP_LIVE=1` enables the live suite, which uses real credentials, installs the global bridge and can incur charges.
