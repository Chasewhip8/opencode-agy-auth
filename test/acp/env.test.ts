import { describe, expect, it } from "vitest";
import { applyAgyAuthEnv, buildAgyEnv } from "../../packages/opencode/acp/env";

describe("buildAgyEnv", () => {
  const bridge = { url: "http://x", token: "t" };
  it("sets bridge vars without mutating base", () => {
    const base = { A: "1", GOOGLE_API_KEY: "g" };
    const env = buildAgyEnv(base, { method: "oauth-personal" }, bridge);
    expect(env.AGY_ACP_BRIDGE_URL).toBe("http://x");
    expect(env.AGY_ACP_BRIDGE_TOKEN).toBe("t");
    expect(env.GEMINI_API_KEY).toBeUndefined();
    expect(env.AGY_ADC_AUTH).toBeUndefined();
    expect(env.A).toBe("1");
    expect(base).toEqual({ A: "1", GOOGLE_API_KEY: "g" });
  });
  it("api key replaces GOOGLE_API_KEY", () => {
    const env = buildAgyEnv({ GOOGLE_API_KEY: "g" }, { method: "gemini-api-key", apiKey: "k" }, bridge);
    expect(env.GEMINI_API_KEY).toBe("k");
    expect("GOOGLE_API_KEY" in env).toBe(false);
  });
  it("agent-platform sets ADC", () => {
    expect(buildAgyEnv({}, { method: "agent-platform" }, bridge).AGY_ADC_AUTH).toBe("true");
  });
  it("omitted bridge fields strip inherited bridge vars without mutating base", () => {
    const base = {
      A: "1",
      AGY_ACP_BRIDGE_URL: "http://127.0.0.1:9999/mcp",
      AGY_ACP_BRIDGE_TOKEN: "inherited-tok",
    };
    const strippedBoth = buildAgyEnv(base, { method: "oauth-personal" });
    expect("AGY_ACP_BRIDGE_URL" in strippedBoth).toBe(false);
    expect("AGY_ACP_BRIDGE_TOKEN" in strippedBoth).toBe(false);
    expect(strippedBoth.A).toBe("1");
    expect(base).toEqual({
      A: "1",
      AGY_ACP_BRIDGE_URL: "http://127.0.0.1:9999/mcp",
      AGY_ACP_BRIDGE_TOKEN: "inherited-tok",
    });

    const replaced = buildAgyEnv(base, { method: "oauth-personal" }, bridge);
    expect(replaced.AGY_ACP_BRIDGE_URL).toBe(bridge.url);
    expect(replaced.AGY_ACP_BRIDGE_TOKEN).toBe(bridge.token);
  });
});

describe("applyAgyAuthEnv", () => {
  it("leaves oauth-personal env untouched and does not mutate base", () => {
    const base = { A: "1", GOOGLE_API_KEY: "g" };
    const env = applyAgyAuthEnv(base, { method: "oauth-personal" });
    expect(env).toEqual({ A: "1", GOOGLE_API_KEY: "g" });
    expect(env).not.toBe(base);
    expect("AGY_ACP_BRIDGE_URL" in env).toBe(false);
  });
  it("api key replaces GOOGLE_API_KEY", () => {
    const env = applyAgyAuthEnv({ GOOGLE_API_KEY: "g" }, { method: "gemini-api-key", apiKey: "k" });
    expect(env.GEMINI_API_KEY).toBe("k");
    expect("GOOGLE_API_KEY" in env).toBe(false);
  });
  it("agent-platform sets ADC", () => {
    expect(applyAgyAuthEnv({}, { method: "agent-platform" }).AGY_ADC_AUTH).toBe("true");
  });
});
