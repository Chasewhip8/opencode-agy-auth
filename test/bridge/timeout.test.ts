import { describe, expect, it } from "vitest";
import { resolveSoftTimeoutMs } from "../../packages/opencode/bridge/timeout";

describe("bridge reply deadline", () => {
  const env = { OPENCODE_AGY_TOOL_TIMEOUT_MS: "90000" };

  it("prefers a provider override, then the environment, then the default", () => {
    expect(resolveSoftTimeoutMs({ toolTimeout: 60_000 }, env)).toBe(60_000);
    expect(resolveSoftTimeoutMs({}, env)).toBe(90_000);
    expect(resolveSoftTimeoutMs(undefined, {})).toBe(170_000);
  });

  it.each(["300000", 0, -5, NaN, 1.5, Infinity])("ignores invalid provider option %s", (toolTimeout) => {
    expect(resolveSoftTimeoutMs({ toolTimeout }, env)).toBe(90_000);
  });

  it.each(["abc", "", " ", "-1"])("ignores invalid environment setting %j", (value) => {
    expect(resolveSoftTimeoutMs({}, { OPENCODE_AGY_TOOL_TIMEOUT_MS: value })).toBe(170_000);
  });

  it.each([
    [10, 1_000],
    [180_000, 170_000],
    [10_000_000, 170_000],
  ] as const)("bounds %i ms to %i ms from either source", (requested, expected) => {
    expect(resolveSoftTimeoutMs({ toolTimeout: requested }, {})).toBe(expected);
    expect(resolveSoftTimeoutMs({}, { OPENCODE_AGY_TOOL_TIMEOUT_MS: String(requested) })).toBe(expected);
  });
});
