import { execFileSync } from "node:child_process";
import type { TestProject } from "vitest/node";

function buildBridge() {
  execFileSync("bun", ["run", "build:agy"], { stdio: "pipe" });
}

export default function setup(project: TestProject) {
  buildBridge();
  project.onTestsRerun(buildBridge);
}
