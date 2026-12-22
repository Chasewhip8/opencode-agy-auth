// Run a real local OpenCode binary against a disposable home and a synthetic CLI.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { randomUUID } from "node:crypto";
import { once } from "node:events";
import { chmodSync, cpSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import { pathToFileURL } from "node:url";

const dir = mkdtempSync(join(tmpdir(), "agy-opencode-"));
const home = join(dir, "home");
const cli = join(dir, "agy");
const plugin = join(dir, "bundle");
const password = randomUUID();
const providerID = "google-agy-acp";
const id = "gemini-4-neon";
const projects = ["one", "two", "three", "four"].map((name) => ({ directory: join(home, name) }));
const pending = [];
const barrier = createServer((_, res) => {
  pending.push(res);
  if (pending.length === projects.length) for (const peer of pending.splice(0)) peer.end();
});

async function run(levels) {
  const signal = AbortSignal.timeout(45000);
  const server = spawn(process.env.OPENCODE_BIN ?? "opencode", ["serve", "--hostname", "127.0.0.1", "--port", "0"], {
    cwd: home,
    stdio: ["ignore", "pipe", "pipe"],
    env: {
      HOME: home,
      PATH: `${dir}:${process.env.PATH}`,
      TMPDIR: join(dir, "tmp"),
      XDG_CONFIG_HOME: join(dir, "config"),
      XDG_STATE_HOME: join(dir, "state"),
      XDG_DATA_HOME: join(dir, "data"),
      XDG_RUNTIME_DIR: join(dir, "run"),
      XDG_CACHE_HOME: join(dir, "cache"),
      OPENCODE_CONFIG: join(dir, "opencode.json"),
      OPENCODE_PASSWORD: password,
      OPENCODE_CONFIG_PROJECT_DISABLE: "1",
      OPENCODE_DISABLE_MODELS_FETCH: "1",
      OPENCODE_DISABLE_FILEWATCHER: "1",
      OPENCODE_DISABLE_FFF: "1",
      OPENCODE_DISABLE_CLAUDE_CODE: "1",
      OPENCODE_AGY_PATH: cli,
      TEST_AGY_BARRIER: `http://127.0.0.1:${barrier.address().port}`,
    },
  });
  const stopped = once(server, "close");
  let output = "";
  try {
    const url = await new Promise((resolve, reject) => {
      function read(chunk) {
        output += chunk;
        const address = output.match(/server listening on (http:\/\/127\.0\.0\.1:\d+)/);
        if (address) resolve(address[1]);
      }
      server.stdout.on("data", read);
      server.stderr.on("data", read);
      server.once("error", reject);
      server.once("exit", () => reject(new Error("OpenCode exited before listening")));
      signal.addEventListener("abort", () => reject(signal.reason));
    });
    async function api(directory, path, body) {
      const target = new URL(`/api/${path}`, url);
      target.searchParams.set("location[directory]", directory);
      const res = await fetch(target, {
        signal,
        method: body ? "POST" : "GET",
        body: body && JSON.stringify(body),
        headers: {
          authorization: `Basic ${Buffer.from(`opencode:${password}`).toString("base64")}`,
          "content-type": "application/json",
        },
      });
      const text = await res.text();
      assert(res.ok, `${path} ${res.status}: ${text.slice(0, 600)}`);
      const value = text && JSON.parse(text);
      return value?.data ?? value;
    }
    const ready = async ({ directory }) => {
      for (;;) {
        const plugin = (await api(directory, "plugin")).find((p) => p.id === "google-agy");
        assert.notEqual(plugin?.state.status, "failed", JSON.stringify(plugin));
        if (plugin?.state.status === "active") return;
        await delay(40, undefined, { signal });
      }
    };
    await ready(projects[0]);
    if (!projects[0].session) {
      await api(projects[0].directory, "credential", {
        integrationID: providerID,
        activate: true,
        value: { type: "external", methodID: "oauth-personal" },
      });
    }
    await Promise.all(projects.map(ready));
    for (const variant of levels) {
      await Promise.all(
        projects.map(async (project) => {
          const { directory } = project;
          const model = { providerID, id, ...(variant && { variant }) };
          const first = !project.session;
          if (first) {
            const models = (await api(directory, "model")).filter((m) => m.providerID === providerID);
            assert.deepEqual(
              models.map((m) => m.id),
              [id],
            );
            assert.deepEqual(
              models[0].variants.map((v) => v.id),
              ["low", "medium", "high", "xhigh"],
            );
            assert.equal(models[0].experimental.defaultVariant, "high");
            project.session = (await api(directory, "session", { location: { directory }, title: "Test", model })).id;
          } else {
            await api(directory, `session/${project.session}/model`, { model });
          }
          const session = `session/${project.session}`;
          const text = randomUUID();
          await api(directory, `${session}/prompt`, { text });
          await api(directory, `experimental/${session}/wait`, {});
          const calls = readFileSync(join(home, "calls"), "utf8")
            .trim()
            .split("\n")
            .map((l) => JSON.parse(l));
          const turn = calls.filter((c) => c.cwd === directory && c.method === "session/prompt").at(-1);
          assert.deepEqual(turn?.prompt, [{ type: "text", text }]);
          assert.equal(turn.currentModelId, `${id}-${variant ?? "high"}`);
          project.conversation ??= turn.sessionId;
          assert.equal(turn.sessionId, project.conversation);
          const messages = await api(directory, `${session}/message`);
          const last = messages
            .filter((m) => m.type === "assistant")
            .sort((a, b) => a.time.created - b.time.created)
            .at(-1);
          assert.deepEqual(last.model, { variant: "default", ...model });
          assert.equal(last.tokens.cache.read, first ? 0 : 4096);
        }),
      );
    }
  } catch (error) {
    console.error(output.slice(-1400));
    throw error;
  } finally {
    server.kill("SIGTERM");
    const kill = setTimeout(() => server.kill("SIGKILL"), 2000);
    await stopped;
    clearTimeout(kill);
  }
}

try {
  for (const name of ["tmp", "config", "state", "run", "data", "cache", "bundle"]) mkdirSync(join(dir, name));
  for (const { directory } of projects) mkdirSync(directory, { recursive: true });
  const { files } = JSON.parse(readFileSync("package.json", "utf8"));
  for (const path of ["package.json", ...files]) cpSync(path, join(plugin, path), { recursive: true });
  cpSync("test/fixtures/smoke-agy.mjs", cli);
  chmodSync(cli, 0o700);
  writeFileSync(
    join(dir, "opencode.json"),
    JSON.stringify({ plugins: ["-opencode.browser", pathToFileURL(plugin).href] }),
  );
  barrier.listen(0, "127.0.0.1");
  await once(barrier, "listening");
  await run([undefined, "xhigh"]);
  await run(["high", "low", "medium"]);
  const calls = readFileSync(join(home, "calls"), "utf8")
    .trim()
    .split("\n")
    .map((l) => JSON.parse(l));
  assert.equal(new Set(projects.map((p) => p.conversation)).size, projects.length);
  for (const project of projects) {
    const own = calls.filter((c) => c.cwd === project.directory);
    const created = own.filter((c) => c.method === "session/new");
    const resumed = own.filter((c) => c.method === "session/resume");
    assert.equal(created.length, 1);
    assert.equal(resumed.length, 1);
    assert.deepEqual(resumed[0].meta, created[0].meta);
    assert.equal(own.filter((c) => c.method === "session/prompt").length, 5);
  }
  console.log("Passed: four concurrent locations, twenty delta-only prompts, one resume each after restart.");
} finally {
  barrier.close();
  barrier.closeAllConnections();
  rmSync(dir, { recursive: true, force: true });
}
