import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    environment: "node",
    env: {
      OPENCODE_HEADLESS: "1",
    },
    include: ["test/**/*.test.ts"],
    globalSetup: "./test/fixtures/build-bridge.ts",
    watchTriggerPatterns: [
      {
        pattern: /packages\/agy\//,
        testsToRun: () => ["test/bridge/install.test.ts", "test/bridge/proxy.test.ts"],
      },
    ],
    passWithNoTests: false,
    coverage: {
      provider: "v8",
      reporter: ["text", "json", "lcov"],
      include: ["packages/opencode/**/*.ts"],
      thresholds: {
        lines: 95,
        functions: 95,
        statements: 94,
        branches: 85,
      },
    },
  },
});
