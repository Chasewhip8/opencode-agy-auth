import { execFile } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { Effect } from "effect";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import type { ExecFn } from "../../packages/opencode/acp/binary";
import {
  AGY_PLUGIN_NOTICE,
  type AgyPluginStamp,
  agyPluginTemplateDir,
  bridgeLaunchEnv,
  ensureAgyPluginEffect,
  createAgyPluginInstaller as installer,
  parsePluginListState,
} from "../../packages/opencode/bridge/install";
import {
  AGY_SIDE_SPAWN_ARGS,
  AGY_SPAWN_ARGS,
  BRIDGE_SERVER_NAME,
  BRIDGE_TOOL_NAME,
} from "../../packages/opencode/constants";

const here = path.dirname(fileURLToPath(import.meta.url));
const fakeCli = path.join(here, "..", "fixtures", "fake-agy-cli.mjs");
const root = path.join(here, "..", "..");
const { version } = JSON.parse(fs.readFileSync(path.join(root, "packages/agy/plugin.json"), "utf8"));
function createAgyPluginInstaller(options: Parameters<typeof installer>[0]) {
  const ensure = Effect.runSync(installer(options));
  return () => Effect.runPromise(ensure);
}
const ensureAgyPlugin = (options: Parameters<typeof ensureAgyPluginEffect>[0]) =>
  Effect.runPromise(ensureAgyPluginEffect(options));
const mode = (file: string) => fs.statSync(file).mode & 0o777;

let tmp: string;
let statePath: string;
let logPath: string;
let dataDir: string;

const exec: ExecFn = (_file, args) =>
  new Promise((resolve, reject) => {
    execFile(
      process.execPath,
      [fakeCli, ...args],
      {
        env: { ...process.env, FAKE_AGY_STATE: statePath, FAKE_AGY_LOG: logPath },
      },
      (error, stdout, stderr) => {
        if (error) {
          const e = new Error(error.message) as Error & { stderr: string };
          e.stderr = String(stderr);
          reject(e);
        } else resolve({ stdout: String(stdout), stderr: String(stderr) });
      },
    );
  });

function log(): string[] {
  try {
    return fs.readFileSync(logPath, "utf8").split("\n").filter(Boolean);
  } catch {
    return [];
  }
}
function setState(plugins: string[]): void {
  fs.writeFileSync(statePath, JSON.stringify({ plugins }));
}
function stampPath(): string {
  return path.join(dataDir, "agy-plugin", "installed.json");
}
function writeStamp(partial: Partial<AgyPluginStamp>): void {
  fs.mkdirSync(path.dirname(stampPath()), { recursive: true });
  fs.writeFileSync(
    stampPath(),
    JSON.stringify({
      version,
      nodePath: process.execPath,
      dir: "/x",
      installedAt: 1,
      ...partial,
    }),
  );
}
const base = () => ({
  agyPath: "agy",
  dataDir,
  nodePath: process.execPath,
  exec,
});

beforeEach(() => {
  tmp = fs.mkdtempSync(path.join(os.tmpdir(), "agy-plugin-"));
  statePath = path.join(tmp, "state.json");
  logPath = path.join(tmp, "log.txt");
  dataDir = path.join(tmp, "data");
  delete process.env.FAKE_AGY_INSTALL_FAIL;
});
afterEach(() => {
  delete process.env.FAKE_AGY_INSTALL_FAIL;
  fs.rmSync(tmp, { recursive: true, force: true });
});

describe("template", () => {
  function parseFrontmatter(md: string) {
    const match = /^---\n([\s\S]*?)\n---\n([\s\S]*)$/.exec(md);
    expect(match).not.toBeNull();
    const front: Record<string, unknown> = {};
    for (const line of match![1]!.split("\n")) {
      const [k, ...rest] = line.split(":");
      const v = rest.join(":").trim();
      if (v === "true") front[k!] = true;
      else if (v === "false") front[k!] = false;
      else if (v.startsWith("["))
        front[k!] = v
          .slice(1, -1)
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean);
      else front[k!] = v;
    }
    return { front, body: match![2]! };
  }

  it("launches the installed agents with no agy builtins and exposes MCP only to the primary agent", async () => {
    const { dir } = await ensureAgyPlugin(base());
    const plugin = JSON.parse(fs.readFileSync(path.join(dir, "plugin.json"), "utf8"));
    expect(plugin.name).toBe("opencode-bridge");
    expect(plugin.version).toBe(version);

    const primary = parseFrontmatter(fs.readFileSync(path.join(dir, "agents", "opencode.md"), "utf8"));
    expect(primary.front).toMatchObject({
      name: AGY_SPAWN_ARGS.at(-1),
      mainAgent: true,
      subagent: false,
      enable_mcp_tools: true,
      tools: [],
    });
    expect(primary.body).toContain(BRIDGE_TOOL_NAME);
    expect(primary.body).toContain(BRIDGE_SERVER_NAME);

    const side = parseFrontmatter(fs.readFileSync(path.join(dir, "agents", "opencode-side.md"), "utf8"));
    expect(side.front).toMatchObject({
      name: AGY_SIDE_SPAWN_ARGS.at(-1),
      mainAgent: true,
      subagent: false,
      enable_mcp_tools: false,
      tools: [],
    });
    const mcp = JSON.parse(fs.readFileSync(path.join(dir, "mcp_config.json"), "utf8"));
    expect(Object.keys(mcp.mcpServers).map((key) => `${plugin.name}_${key}`)).toEqual([BRIDGE_SERVER_NAME]);
  });
});

describe("installed MCP configuration", () => {
  it("uses an absolute proxy path with no per-user settings on the global server", async () => {
    const { dir } = await ensureAgyPlugin({ ...base(), nodePath: "/usr/bin/node" });
    expect(path.dirname(dir)).toBe(path.join(dataDir, "agy-plugin"));
    const cfg = JSON.parse(fs.readFileSync(path.join(dir, "mcp_config.json"), "utf8"));
    const proxy = path.resolve(dir, "bridge-proxy.mjs");
    expect(cfg.mcpServers).toEqual({ bridge: { command: "/usr/bin/node", args: [proxy] } });
    expect(fs.existsSync(proxy)).toBe(true);
    expect(fs.existsSync(path.join(dir, "agents", "opencode-side.md"))).toBe(true);
  });

  it("changes the launcher without modifying a running proxy's configuration", async () => {
    const { dir: withEnv } = await ensureAgyPlugin({
      ...base(),
      nodePath: "/opt/opencode",
      launchEnv: { BUN_BE_BUN: "1" },
    });
    const cfg = JSON.parse(fs.readFileSync(path.join(withEnv, "mcp_config.json"), "utf8"));
    expect(cfg.mcpServers.bridge.command).toBe("/opt/opencode");
    expect(cfg.mcpServers.bridge.env).toEqual({ BUN_BE_BUN: "1" });

    const { dir: without } = await ensureAgyPlugin({ ...base(), nodePath: "/usr/bin/node" });
    expect(without).not.toBe(withEnv);
    expect(
      JSON.parse(fs.readFileSync(path.join(without, "mcp_config.json"), "utf8")).mcpServers.bridge,
    ).not.toHaveProperty("env");
    expect(JSON.parse(fs.readFileSync(path.join(withEnv, "mcp_config.json"), "utf8"))).toEqual(cfg);
  });
});

describe("bridgeLaunchEnv", () => {
  it("runs a bun-compiled host as bun", () => {
    expect(bridgeLaunchEnv({ node: "24.0.0", bun: "1.3.0" })).toEqual({ BUN_BE_BUN: "1" });
  });

  it("needs no env under node", () => {
    expect(bridgeLaunchEnv({ node: "24.0.0" })).toBeUndefined();
  });
});

describe("parsePluginListState", () => {
  it("detects enabled bullet entry", () => {
    expect(parsePluginListState("Installed plugins:\n- opencode-bridge (enabled, 1.0.2)\n")).toBe("enabled");
  });

  it("detects disabled bullet entry", () => {
    expect(parsePluginListState("Installed plugins:\n- opencode-bridge (disabled, 1.0.2)\n")).toBe("disabled");
  });

  it("detects bare plugin name as enabled", () => {
    expect(parsePluginListState("opencode-bridge\n")).toBe("enabled");
  });

  it("handles asterisk bullet, parens without space, CRLF, and uppercase DISABLED", () => {
    expect(parsePluginListState("  * opencode-bridge(DISABLED, 1.0.2)\r\n")).toBe("disabled");
  });

  it("does not match plugin names that only share a prefix", () => {
    expect(parsePluginListState("- opencode-bridge-other (enabled, 1.0.0)\n")).toBe("missing");
  });

  it("returns missing on empty output", () => {
    expect(parsePluginListState("")).toBe("missing");
  });

  it("ignores the word disabled when it is part of the plugin name", () => {
    expect(parsePluginListState("- disabled-helper (enabled, 1.0.0)\n", "disabled-helper")).toBe("enabled");
    expect(parsePluginListState("- disabled-helper (disabled, 1.0.0)\n", "disabled-helper")).toBe("disabled");
  });
});

describe("ensureAgyPlugin", () => {
  it("refreshes the bridge even when file size and manifest version are unchanged", async () => {
    const templateDir = path.join(tmp, "template");
    fs.cpSync(agyPluginTemplateDir(), templateDir, { recursive: true });
    const options = { ...base(), templateDir };
    const agent = "agents/opencode.md";
    const file = path.join(templateDir, agent);
    const original = fs.readFileSync(file, "utf8");
    const before = `${original}\nA\n`;
    const revised = `${original}\nB\n`;
    fs.writeFileSync(file, before);
    const first = await ensureAgyPlugin(options);
    fs.writeFileSync(file, revised);

    const next = await ensureAgyPlugin(options);
    expect(next.status).toBe("updated");
    expect(next.version).toBe(first.version);
    expect(next.dir).not.toBe(first.dir);
    expect(fs.readFileSync(path.join(next.dir, agent), "utf8")).toBe(revised);
    expect(fs.readFileSync(path.join(first.dir, agent), "utf8")).toBe(before);
    expect(await ensureAgyPlugin(options)).toMatchObject({ status: "current", dir: next.dir });
  });

  it("reads the bridge version from the template it installs", async () => {
    const templateDir = path.join(tmp, "next");
    fs.cpSync(agyPluginTemplateDir(), templateDir, { recursive: true });
    fs.writeFileSync(
      path.join(templateDir, "plugin.json"),
      JSON.stringify({ name: "opencode-bridge", version: "7.8.9" }),
    );
    const result = await ensureAgyPlugin({ ...base(), templateDir });
    expect(result.version).toBe("7.8.9");
    expect(path.basename(result.dir)).toMatch(/^7\.8\.9-/);
    expect(JSON.parse(fs.readFileSync(stampPath(), "utf8")).version).toBe("7.8.9");
  });

  it.each([
    { name: "other", version: "1.0.0" },
    { name: "opencode-bridge", version: "../bad" },
  ])("rejects a mismatched template before changing agy's registry: %o", async (manifest) => {
    const templateDir = path.join(tmp, "invalid");
    fs.mkdirSync(templateDir);
    fs.writeFileSync(path.join(templateDir, "plugin.json"), JSON.stringify(manifest));
    await expect(ensureAgyPlugin({ ...base(), templateDir })).rejects.toThrow(/Invalid opencode-bridge manifest/);
    expect(log()).toEqual([]);
    expect(fs.existsSync(stampPath())).toBe(false);
  });

  it("replaces a stale launch command even when every installed file still exists", async () => {
    const first = await ensureAgyPlugin(base());
    const config = path.join(first.dir, "mcp_config.json");
    fs.writeFileSync(config, "{}");
    const next = await ensureAgyPlugin(base());
    expect(next.status).toBe("updated");
    expect(next.dir).not.toBe(first.dir);
    expect(fs.readFileSync(config, "utf8")).toBe("{}");
    const installed = JSON.parse(fs.readFileSync(path.join(next.dir, "mcp_config.json"), "utf8"));
    expect(installed.mcpServers.bridge.command).toBe(process.execPath);
  });

  it.each(["clean", "partial", "linked"])(
    "installs a private copy from an immutable template (%s)",
    async (fixture) => {
      const templateDir = path.join(tmp, "immutable");
      fs.cpSync(agyPluginTemplateDir(), templateDir, { recursive: true });
      const files = ["plugin.json", "bridge-proxy.mjs", "LICENSE", "agents/opencode.md", "agents/opencode-side.md"];
      const placeholder = path.join(templateDir, "mcp_config.json");
      const original = Buffer.from("Not the generated MCP configuration");
      fs.writeFileSync(placeholder, original);
      const old = path.join(dataDir, "agy-plugin", version);
      const sentinel = path.join(dataDir, "unrelated");
      const readonlyDirs = [templateDir, path.join(templateDir, "agents")];
      try {
        for (const name of [...files, "mcp_config.json"]) fs.chmodSync(path.join(templateDir, name), 0o444);
        for (const dir of readonlyDirs) fs.chmodSync(dir, 0o555);
        if (fixture !== "clean") {
          fs.mkdirSync(old, { recursive: true });
          fs.writeFileSync(sentinel, "preserve", { mode: 0o400 });
          fs.symlinkSync(sentinel, path.join(old, "other"));
          if (fixture === "partial") {
            fs.cpSync(templateDir, old, { recursive: true });
            readonlyDirs.push(path.join(old, "agents"));
            // cpSync does not preserve directory permissions on every Node version.
            fs.chmodSync(path.join(old, "agents"), 0o555);
          } else {
            fs.symlinkSync(sentinel, path.join(old, "mcp_config.json"));
          }
        }
        const options = { ...base(), templateDir, launchEnv: { BUN_BE_BUN: "1" } };
        const { dir, status } = await ensureAgyPlugin(options);
        expect(status).toBe("installed");
        expect(mode(dir)).toBe(0o700);
        expect(mode(path.join(dir, "agents"))).toBe(0o700);
        expect(mode(stampPath())).toBe(0o600);
        const config = path.join(dir, "mcp_config.json");
        expect(mode(config)).toBe(0o600);
        expect(JSON.parse(fs.readFileSync(config, "utf8")).mcpServers.bridge).toEqual({
          command: process.execPath,
          args: [path.join(dir, "bridge-proxy.mjs")],
          env: { BUN_BE_BUN: "1" },
        });
        for (const name of files) {
          expect(fs.readFileSync(path.join(dir, name))).toEqual(fs.readFileSync(path.join(templateDir, name)));
        }
        expect(mode(placeholder)).toBe(0o444);
        expect(fs.readFileSync(placeholder)).toEqual(original);
        expect(await ensureAgyPlugin(options)).toEqual({ dir, status: "current", version });
        expect(log().filter((line) => line.startsWith("plugin install "))).toEqual([`plugin install ${dir}`]);
        if (fixture !== "clean") {
          expect(fs.readlinkSync(path.join(old, "other"))).toBe(sentinel);
          expect(fs.readFileSync(sentinel, "utf8")).toBe("preserve");
          expect(mode(sentinel)).toBe(0o400);
        }
        if (fixture === "linked") expect(fs.readlinkSync(path.join(old, "mcp_config.json"))).toBe(sentinel);
        if (fixture === "partial") expect(mode(path.join(old, "agents"))).toBe(0o555);
      } finally {
        for (const dir of readonlyDirs) fs.chmodSync(dir, 0o700);
      }
    },
  );

  it.each(["agy-plugin", "agy-plugin/installed.json"])(
    "refuses a dangling symlink at %s before invoking agy",
    async (name) => {
      const link = path.join(dataDir, name);
      const target = path.join(tmp, "unrelated");
      fs.mkdirSync(path.dirname(link), { recursive: true });
      fs.symlinkSync(target, link);
      await expect(ensureAgyPlugin(base())).rejects.toThrow(/linked bridge path/);
      expect(fs.readlinkSync(link)).toBe(target);
      expect(fs.existsSync(target)).toBe(false);
      expect(log()).toEqual([]);
    },
  );

  it("replaces a corrupt hard-linked stamp without changing the unrelated file", async () => {
    const sentinel = path.join(tmp, "unrelated");
    fs.writeFileSync(sentinel, "not a stamp", { mode: 0o400 });
    fs.mkdirSync(path.dirname(stampPath()), { recursive: true });
    fs.linkSync(sentinel, stampPath());
    const { dir } = await ensureAgyPlugin(base());
    expect(JSON.parse(fs.readFileSync(stampPath(), "utf8")).dir).toBe(dir);
    expect(mode(stampPath())).toBe(0o600);
    expect(fs.readFileSync(sentinel, "utf8")).toBe("not a stamp");
    expect(mode(sentinel)).toBe(0o400);
  });

  it("does not publish a partial copy when a template file is missing", async () => {
    const templateDir = path.join(tmp, "broken");
    fs.cpSync(agyPluginTemplateDir(), templateDir, { recursive: true });
    fs.unlinkSync(path.join(templateDir, "agents", "opencode-side.md"));
    const previous = await ensureAgyPlugin(base());
    const stamp = fs.readFileSync(stampPath());
    const root = path.dirname(stampPath());
    const before = fs.readdirSync(root);
    await expect(ensureAgyPlugin({ ...base(), templateDir, nodePath: "/other" })).rejects.toThrow(/opencode-side.md/);
    expect(fs.readdirSync(root)).toEqual(before);
    expect(fs.readFileSync(stampPath())).toEqual(stamp);
    expect(log()).not.toContain("plugin uninstall opencode-bridge");
    expect(await ensureAgyPlugin(base())).toMatchObject({ status: "current", dir: previous.dir });
  });

  it("installs once and notifies the user once", async () => {
    const notes: string[] = [];
    const ensure = createAgyPluginInstaller({ ...base(), notify: (m) => notes.push(m) });
    await ensure();
    expect(log().some((l) => l.startsWith("plugin install "))).toBe(true);
    expect(fs.statSync(stampPath()).mode & 0o777).toBe(0o600);
    const r2 = await ensureAgyPlugin(base());
    expect(r2.status).toBe("current");
    await ensure();
    expect(log().filter((l) => l.startsWith("plugin install "))).toHaveLength(1);
    expect(notes).toEqual([AGY_PLUGIN_NOTICE]);
  });

  it("reports the installed version and its private directory", async () => {
    const r = await ensureAgyPlugin(base());
    expect(r.status).toBe("installed");
    expect(r.version).toBe(version);
    expect(path.dirname(r.dir)).toBe(path.join(dataDir, "agy-plugin"));
    expect(path.basename(r.dir).startsWith(`${version}-`)).toBe(true);
  });

  it("reinstalls when the recorded version or executable changes", async () => {
    for (const partial of [{ version: "0.0.1" }, { nodePath: "/other/node" }]) {
      fs.rmSync(logPath, { force: true });
      setState(["opencode-bridge"]);
      writeStamp(partial);
      const notes: string[] = [];
      const ensure = createAgyPluginInstaller({ ...base(), notify: (m) => notes.push(m) });
      await ensure();
      const l = log();
      expect(l).toContain("plugin uninstall opencode-bridge");
      expect(l.findIndex((x) => x.startsWith("plugin install "))).toBeGreaterThan(
        l.indexOf("plugin uninstall opencode-bridge"),
      );
      expect(notes).toHaveLength(1);
      const r = await ensureAgyPlugin(base());
      expect(r.status).toBe("current");
    }
    setState(["opencode-bridge"]);
    writeStamp({ version: "0.0.1" });
    expect((await ensureAgyPlugin(base())).status).toBe("updated");
  });

  it("reinstalls when the launch environment changes", async () => {
    setState(["opencode-bridge"]);
    writeStamp({});
    const bun = { ...base(), launchEnv: { BUN_BE_BUN: "1" } };
    expect((await ensureAgyPlugin(bun)).status).toBe("updated");
    expect(log()).toContain("plugin uninstall opencode-bridge");
    expect((await ensureAgyPlugin(bun)).status).toBe("current");
    expect((await ensureAgyPlugin(base())).status).toBe("updated");
    expect((await ensureAgyPlugin(base())).status).toBe("current");
  });

  it("reinstalls when agy no longer lists the bridge", async () => {
    await ensureAgyPlugin(base());
    setState([]);
    fs.rmSync(logPath, { force: true });
    const r = await ensureAgyPlugin(base());
    expect(r.status).toBe("installed");
    expect(log().some((l) => l.startsWith("plugin install "))).toBe(true);
  });

  it("reinstalls when the private directory is missing", async () => {
    const first = await ensureAgyPlugin(base());
    expect((await ensureAgyPlugin(base())).status).toBe("current");
    fs.rmSync(first.dir, { recursive: true, force: true });
    fs.rmSync(logPath, { force: true });
    const r = await ensureAgyPlugin(base());
    expect(r.status).toBe("updated");
    expect(fs.existsSync(path.join(r.dir, "bridge-proxy.mjs"))).toBe(true);
    expect(log().some((l) => l.startsWith("plugin install "))).toBe(true);
  });

  it("replaces an incomplete stamped copy and leaves its other files untouched", async () => {
    const first = await ensureAgyPlugin(base());
    fs.unlinkSync(path.join(first.dir, "mcp_config.json"));
    const second = await ensureAgyPlugin(base());
    expect(second.status).toBe("updated");
    expect(second.dir).not.toBe(first.dir);
    expect(fs.existsSync(path.join(first.dir, "bridge-proxy.mjs"))).toBe(true);
    expect(fs.existsSync(path.join(first.dir, "mcp_config.json"))).toBe(false);
    expect(mode(path.join(second.dir, "mcp_config.json"))).toBe(0o600);
  });

  it("leaves other plugins installed", async () => {
    setState(["lean-ctx"]);
    await ensureAgyPlugin(base());
    writeStamp({ version: "0.0.1" });
    await ensureAgyPlugin(base());
    expect(log().some((l) => l.includes("lean-ctx"))).toBe(false);
    expect(JSON.parse(fs.readFileSync(statePath, "utf8")).plugins).toContain("lean-ctx");
  });

  it("reports install failures and allows retry without a stale stamp", async () => {
    process.env.FAKE_AGY_INSTALL_FAIL = "1";
    const ensure = createAgyPluginInstaller({ ...base(), notify: () => {} });
    await expect(ensure()).rejects.toThrow(/install failed[\s\S]*agy plugin install/);
    expect(fs.existsSync(stampPath())).toBe(false);
    delete process.env.FAKE_AGY_INSTALL_FAIL;
    await expect(ensure()).resolves.toBeUndefined();
    expect(fs.existsSync(stampPath())).toBe(true);
  });

  it("shares one installation across concurrent calls", async () => {
    const ensure = createAgyPluginInstaller({ ...base(), notify: () => {} });
    await Promise.all([ensure(), ensure()]);
    expect(log().filter((l) => l.startsWith("plugin install "))).toHaveLength(1);
  });

  it("serializes separate project registrations sharing agy's global plugin", async () => {
    const notes: string[] = [];
    const project = () => createAgyPluginInstaller({ ...base(), notify: (msg) => notes.push(msg) });
    const first = project();
    const second = project();
    await Promise.all([first(), second()]);
    const stamp = JSON.parse(fs.readFileSync(stampPath(), "utf8"));
    expect(log()).toEqual(["plugin list", `plugin install ${stamp.dir}`, "plugin list"]);
    expect(notes).toEqual([AGY_PLUGIN_NOTICE]);
    await Promise.all([first(), second()]);
    expect(log()).toHaveLength(3);
  });

  it("recovers from a corrupt stamp even if uninstall fails", async () => {
    fs.mkdirSync(path.dirname(stampPath()), { recursive: true });
    fs.writeFileSync(stampPath(), "{not json");
    const failing: ExecFn = (file, args, opts) =>
      args[1] === "uninstall" ? Promise.reject(new Error("nope")) : exec(file, args, opts);
    setState(["opencode-bridge"]);
    const r = await ensureAgyPlugin({ ...base(), exec: failing });
    expect(r.status).toBe("updated");
  });

  it("installs when agy cannot list plugins", async () => {
    const noList: ExecFn = (file, args, opts) =>
      args[1] === "list" ? Promise.reject(new Error("boom")) : exec(file, args, opts);
    const r = await ensureAgyPlugin({ ...base(), exec: noList });
    expect(r.status).toBe("installed");
  });

  it("reports the install error message when stderr is empty", async () => {
    const bad: ExecFn = (file, args, opts) =>
      args[1] === "install" ? Promise.reject(new Error("spawn ENOENT")) : exec(file, args, opts);
    await expect(ensureAgyPlugin({ ...base(), exec: bad })).rejects.toThrow(/spawn ENOENT/);
  });

  it("enables a current but disabled bridge without reinstalling", async () => {
    const first = await ensureAgyPlugin(base());
    const calls: string[][] = [];
    const customExec: ExecFn = async (file, args, opts) => {
      calls.push([...args]);
      if (args[1] === "list") {
        return { stdout: `Installed plugins:\n- opencode-bridge (disabled, ${version})\n`, stderr: "" };
      }
      if (args[1] === "enable") {
        return { stdout: "", stderr: "" };
      }
      return exec(file, args, opts);
    };
    const r = await ensureAgyPlugin({ ...base(), exec: customExec });
    expect(r).toEqual({ status: "updated", dir: first.dir, version });
    expect(calls).toEqual([
      ["plugin", "list"],
      ["plugin", "enable", "opencode-bridge"],
    ]);
  });

  it("reinstalls a disabled bridge if enabling fails", async () => {
    await ensureAgyPlugin(base());
    const calls: string[][] = [];
    const customExec: ExecFn = async (file, args, opts) => {
      calls.push([...args]);
      if (args[1] === "list") {
        return { stdout: `- opencode-bridge (disabled, ${version})\n`, stderr: "" };
      }
      if (args[1] === "enable") {
        throw new Error("open /plugin in the interactive CLI");
      }
      return exec(file, args, opts);
    };
    const r = await ensureAgyPlugin({ ...base(), exec: customExec });
    expect(r.status).toBe("updated");
    expect(calls.map((c) => c[1])).toEqual(["list", "enable", "uninstall", "install"]);
    expect(calls[1]).toEqual(["plugin", "enable", "opencode-bridge"]);
    expect(calls[2]).toEqual(["plugin", "uninstall", "opencode-bridge"]);
    expect(calls[3]).toEqual(["plugin", "install", r.dir]);
  });
});
