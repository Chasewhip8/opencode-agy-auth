import os from "node:os";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  AGY_SIDE_SPAWN_ARGS,
  AGY_SPAWN_ARGS,
  ALLOWED_BUILTINS,
  agyAcpDataDir,
  BRIDGE_SERVER_NAME,
  HANDOVER_TIMEOUT_MS,
  SIDE_POOL_KEY,
  STARTUP_TIMEOUT_MS,
} from "../../packages/opencode/constants";

describe("acp constants", () => {
  it("addresses the server name emitted by agy", () => {
    expect(BRIDGE_SERVER_NAME).toBe("opencode-bridge_bridge");
  });

  it("uses the expected spawn args", () => {
    expect(AGY_SPAWN_ARGS).toEqual(["acp", "--agent", "opencode"]);
    expect(AGY_SIDE_SPAWN_ARGS).toEqual(["acp", "--agent", "opencode-side"]);
    expect(SIDE_POOL_KEY).toBe("\0side");
  });

  it("uses a 60s startup timeout and 10s reload handover timeout", () => {
    expect(STARTUP_TIMEOUT_MS).toBe(60_000);
    expect(HANDOVER_TIMEOUT_MS).toBe(10_000);
  });

  it("allows exactly three builtins, without read_file", () => {
    expect(ALLOWED_BUILTINS).toEqual(new Set(["list_resources", "read_resource", "manage_task"]));
  });

  it("resolves data dir from XDG_DATA_HOME", () => {
    expect(agyAcpDataDir({ XDG_DATA_HOME: "/x" })).toBe("/x/opencode/agy-acp");
  });

  it("falls back to HOME then os.homedir for data dir", () => {
    expect(agyAcpDataDir({ HOME: "/h" })).toBe("/h/.local/share/opencode/agy-acp");
    expect(agyAcpDataDir({})).toBe(`${os.homedir()}/.local/share/opencode/agy-acp`);
  });

  it("resolves the win32 data dir from XDG_DATA_HOME, LOCALAPPDATA, USERPROFILE, HOME, then os.homedir", () => {
    const join = (...p: string[]) => path.join(...p, "opencode", "agy-acp");
    expect(agyAcpDataDir({ XDG_DATA_HOME: "/x", LOCALAPPDATA: "/l" }, "win32")).toBe(join("/x"));
    expect(agyAcpDataDir({ LOCALAPPDATA: "/l", USERPROFILE: "/u" }, "win32")).toBe(join("/l"));
    expect(agyAcpDataDir({ USERPROFILE: "/u", HOME: "/h" }, "win32")).toBe(join("/u", ".local", "share"));
    expect(agyAcpDataDir({ HOME: "/h" }, "win32")).toBe(join("/h", ".local", "share"));
    expect(agyAcpDataDir({}, "win32")).toBe(join(os.homedir(), ".local", "share"));
  });
});
