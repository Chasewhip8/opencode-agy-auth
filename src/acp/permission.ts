import type { AcpPermissionRequest, AcpPermissionResponse } from "./process";
import { classifyToolCall } from "./stream-map";

export function decidePermission(req: AcpPermissionRequest): {
  response: AcpPermissionResponse;
  allowed: boolean;
} {
  // Only bridge calls pass through OpenCode's execution permissions.
  const allowed = req.toolCall != null && classifyToolCall(req.toolCall).kind === "bridge";
  const action = allowed ? "allow" : "reject";
  const options = req.options ?? [];
  const option = options.find((o) => o.kind === `${action}_once`) ?? options.find((o) => o.kind === `${action}_always`);
  return {
    response: { outcome: option ? { outcome: "selected", optionId: option.optionId } : { outcome: "cancelled" } },
    allowed,
  };
}
