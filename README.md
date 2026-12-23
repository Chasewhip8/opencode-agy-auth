# Antigravity CLI for OpenCode

Use local `agy` models in OpenCode. OpenCode runs tools and enforces permissions; `agy` handles Google sign-in and model requests.

## Connect

Use OpenCode 2.6.6, `agy` 1.5.10+ and the Bun version in `package.json`. This [fork](https://github.com/Chasewhip8/opencode-agy-auth) installs from a local checkout.

```sh
bun install --frozen-lockfile --ignore-scripts
bun run build
agy login
```

In `opencode.json`, replace any upstream entry with the **checkout directory**:

```json
{
  "plugins": ["file:///absolute/path/to/opencode-agy-auth"]
}
```

Choose **Antigravity CLI (ACP)** in `/connect`, then select a model and thinking level in `/models`. Changing levels keeps the conversation. For a Gemini API key or Vertex AI, skip `agy login` and choose that method in `/connect`.

If OpenCode can’t find `agy`, set `OPENCODE_AGY_PATH` to its absolute path in the service environment.

If the Google login `authenticate` step stalls during chat startup, the plugin closes the process after the 60-second startup deadline. It waits 2–5 seconds, then tries one fresh process with a 15-second deadline. This happens before opening or resuming a session; it never resends a prompt or tool call. Explicit sign-in errors are returned immediately. Once generation starts, `agy` handles stream retries.

First use installs `opencode-bridge` globally for `agy`. To uninstall, remove the OpenCode entry first, then run `agy plugin uninstall opencode-bridge`. Debug logs (`AGY_ACP_DEBUG=1`) include prompts and tool output.

## Verify

With Node 24 or 26, run `bun run typecheck`, `bun run test:coverage` and `bun run build`. `bun run smoke:opencode` uses a real OpenCode server and a fake CLI. Only `AGY_ACP_LIVE=1` enables tests that use your account and may incur charges.
