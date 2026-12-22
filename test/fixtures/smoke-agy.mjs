#!/usr/bin/env node
// Stand-in for the CLI used only by smoke-opencode.mjs. Refuse a real home.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { randomUUID } from "node:crypto";
import { appendFileSync, existsSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { createInterface } from "node:readline";

const { HOME, TEST_AGY_BARRIER } = process.env;
assert.match(TEST_AGY_BARRIER, /^http:\/\/127\.0\.0\.1:\d+$/);
const installed = join(HOME, "test-mcp.json");
const models = ["low", "medium", "high", "xhigh"].map((id) => ({
  id: `gemini-4-neon-${id}`, label: `Gemini Neon (${id})`,
}));
const [cmd, sub, arg] = process.argv.slice(2);
if (cmd === "--version") console.log("1.6.2");
else if (cmd === "--output-format") console.log(JSON.stringify({ event: "command_result", command: { data: { models } } }));
else if (cmd === "plugin") {
  if (sub === "list" && existsSync(installed)) console.log("opencode-bridge");
  if (sub === "install") writeFileSync(installed, readFileSync(join(arg, "mcp_config.json")));
} else if (cmd !== "acp") process.exitCode = 2;
else await serve();

async function connectBridge() {
  // Launch the private proxy exactly as the plugin told agy to, using the
  // host executable, not the Node runtime running this test.
  const { command, args, env } = JSON.parse(readFileSync(installed, "utf8")).mcpServers.bridge;
  const proxy = spawn(command, args, { env: { ...process.env, ...env }, stdio: ["pipe", "pipe", "inherit"] });
  process.once("exit", () => proxy.kill());
  const replies = createInterface({ input: proxy.stdout })[Symbol.asyncIterator]();
  for (const request of [
    { id: 1, method: "initialize", params: { protocolVersion: "2025-06-18", capabilities: {}, clientInfo: { name: "fixture", version: "1" } } },
    { method: "notifications/initialized" },
    { id: 2, method: "tools/list", params: {} },
  ]) {
    proxy.stdin.write(JSON.stringify({ jsonrpc: "2.0", ...request }) + "\n");
    if (!request.id) continue;
    const reply = JSON.parse((await replies.next()).value);
    assert.equal(reply.id, request.id);
    assert(!reply.error, JSON.stringify(reply.error));
    if (request.method === "tools/list") assert(reply.result.tools.length > 0);
  }
  return proxy;
}

async function serve() {
  const proxy = await connectBridge();
  const send = (value) => console.log(JSON.stringify({ jsonrpc: "2.0", ...value }));
  const availableModels = models.map(({ id, label }) => ({ modelId: id, name: label }));
  let currentModelId = "gemini-4-neon-high";
  let sequence = 0;
  for await (const line of createInterface({ input: process.stdin })) {
    const { id, method, params } = JSON.parse(line);
    if (!method) continue;
    const sessionId = method === "session/new" ? randomUUID() : params?.sessionId;
    const state = join(HOME, `fixture-${sessionId}.json`);
    appendFileSync(join(HOME, "calls"), JSON.stringify({
      method, sessionId, cwd: process.cwd(), currentModelId, prompt: params?.prompt, meta: params?._meta,
    }) + "\n");
    let result = {};
    if (method === "initialize") {
      result = { protocolVersion: 1, agentCapabilities: { sessionCapabilities: { resume: {}, close: {} } } };
    } else if (method === "session/new" || method === "session/resume") {
      if (method === "session/resume") ({ currentModelId, sequence } = JSON.parse(readFileSync(state, "utf8")));
      result = { sessionId, models: { currentModelId, availableModels } };
    } else if (method === "session/set_model") {
      assert(models.some((m) => m.id === params.modelId));
      currentModelId = params.modelId;
    } else if (method === "session/prompt") {
      // Release every project's reply together to exercise concurrent checkpoint writes.
      await fetch(TEST_AGY_BARRIER, { signal: AbortSignal.timeout(15000) });
      send({ method: "session/update", params: {
        sessionId, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "ok" } },
      } });
      result = { stopReason: "end_turn", usage: { inputTokens: 4100, outputTokens: 1, cachedReadTokens: sequence++ ? 4096 : 0 } };
      writeFileSync(state, JSON.stringify({ currentModelId, sequence }));
    }
    if (id !== undefined) send({ id, result });
  }
  proxy.stdin.end();
}
