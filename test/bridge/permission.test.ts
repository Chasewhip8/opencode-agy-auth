import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { describe, expect, it } from "vitest";
import type { AcpPermissionOption, AcpPermissionRequest } from "../../packages/opencode/acp/wire";
import { decidePermission } from "../../packages/opencode/bridge/permission";
import { StreamMapper } from "../../packages/opencode/model/stream";

const BOTH: AcpPermissionOption[] = [
  { optionId: "allow", name: "Allow", kind: "allow_once" },
  { optionId: "deny", name: "Deny", kind: "reject_once" },
];

function req(toolCall: AcpPermissionRequest["toolCall"], options = BOTH): AcpPermissionRequest {
  return { sessionId: "s1", toolCall, options };
}

const bridgeCall = {
  toolCallId: "t1",
  name: "call_mcp_tool",
  rawInput: { ServerName: "opencode-bridge_bridge", ToolName: "read", Arguments: { path: "a" } },
};

describe("decidePermission", () => {
  it("allows the handoff once and leaves execution and read permissions to OpenCode", () => {
    const options: AcpPermissionOption[] = [{ kind: "allow_always", optionId: "always" }, ...BOTH];
    const bridge = { ...bridgeCall, sessionUpdate: "tool_call" as const };
    expect(decidePermission(req(bridge, options)).response.outcome).toEqual({ outcome: "selected", optionId: "allow" });
    const [call] = new StreamMapper().map(bridge).parts;
    if (call?.type !== "tool-call") throw new Error("Expected an OpenCode tool call");
    expect(call.toolName).toBe("read");
    expect(JSON.parse(call.input)).toEqual({ path: "a" });
    expect(call.providerExecuted).toBeFalsy();
    for (const toolCall of [
      { ...bridge, name: "read_file" },
      { ...bridge, rawInput: { ...bridge.rawInput, ServerName: "other" } },
    ]) {
      expect(decidePermission(req(toolCall, options)).response.outcome).toEqual({
        outcome: "selected",
        optionId: "deny",
      });
    }
  });

  it("allows a bridge call with allow_once", () => {
    expect(decidePermission(req(bridgeCall))).toEqual({
      response: { outcome: { outcome: "selected", optionId: "allow" } },
      allowed: true,
    });
  });

  it("rejects read_file", () => {
    const r = decidePermission(req({ toolCallId: "t2", name: "read_file", rawInput: { path: "/x" } }));
    expect(r).toEqual({ response: { outcome: { outcome: "selected", optionId: "deny" } }, allowed: false });
  });

  it("rejects a foreign MCP server", () => {
    const r = decidePermission(
      req({ ...bridgeCall, rawInput: { ServerName: "lean-ctx_server", ToolName: "x", Arguments: {} } }),
    );
    expect(r.response).toEqual({ outcome: { outcome: "selected", optionId: "deny" } });
    expect(r.allowed).toBe(false);
  });

  it("prefers a one-time rejection even for a provider-executed builtin", () => {
    const options: AcpPermissionOption[] = [{ kind: "reject_always", optionId: "never" }, ...BOTH];
    expect(decidePermission(req({ toolCallId: "t3", name: "manage_task" }, options))).toEqual({
      response: { outcome: { outcome: "selected", optionId: "deny" } },
      allowed: false,
    });
  });

  it("rejects a bridge request missing its tool name", () => {
    const rawInput = { ServerName: bridgeCall.rawInput.ServerName };
    expect(decidePermission(req({ ...bridgeCall, rawInput }))).toEqual({
      response: { outcome: { outcome: "selected", optionId: "deny" } },
      allowed: false,
    });
  });

  it("keeps a bridge call eligible for parking when ACP offers no allow option", () => {
    expect(decidePermission(req(bridgeCall, [{ optionId: "deny", kind: "reject_once" }]))).toEqual({
      response: { outcome: { outcome: "cancelled" } },
      allowed: true,
    });
  });

  it("cancels when no reject option exists", () => {
    const r = decidePermission(req({ toolCallId: "t3", name: "run_command" }, [BOTH[0]!]));
    expect(r.response).toEqual({ outcome: { outcome: "cancelled" } });
  });

  it("selects allow_always when it is the only allow option", () => {
    const r = decidePermission(req(bridgeCall, [{ optionId: "always", kind: "allow_always" }]));
    expect(r.response).toEqual({ outcome: { outcome: "selected", optionId: "always" } });
  });

  it("falls back to reject_always", () => {
    const r = decidePermission(
      req({ toolCallId: "t4", name: "write_file" }, [{ optionId: "never", kind: "reject_always" }]),
    );
    expect(r.response).toEqual({ outcome: { outcome: "selected", optionId: "never" } });
  });

  it("rejects read_file of OpenCode tool-output and shell output files", () => {
    const data = mkdtempSync(path.join(os.tmpdir(), "agy-perm-"));
    const toolOut = path.join(data, "opencode", "tool-output", "tool_abc");
    const shellOut = path.join(data, "opencode", "shell", "189d24e8", "sh_1.out");
    mkdirSync(path.dirname(toolOut), { recursive: true });
    mkdirSync(path.dirname(shellOut), { recursive: true });
    writeFileSync(toolOut, "x");
    writeFileSync(shellOut, "1\n");
    try {
      for (const file of [toolOut, shellOut]) {
        const r = decidePermission(req({ toolCallId: "r1", name: "read_file", rawInput: { Path: file } }));
        expect(r).toEqual({ response: { outcome: { outcome: "selected", optionId: "deny" } }, allowed: false });
      }
    } finally {
      rmSync(data, { recursive: true, force: true });
    }
  });

  it("treats a missing tool call and options as a violation", () => {
    const r = decidePermission({ sessionId: "s1" } as unknown as AcpPermissionRequest);
    expect(r).toEqual({ response: { outcome: { outcome: "cancelled" } }, allowed: false });
  });
});
