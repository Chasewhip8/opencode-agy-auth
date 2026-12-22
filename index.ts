import { Plugin } from "@opencode/plugin/effect";
import { Effect } from "effect";
import { registerAgyAcpProvider } from "./src/acp/register";

// OpenCode keys persistent storage by this ID, not the provider ID.
export default Plugin.define({
  id: "google-agy",
  effect: (ctx) => Effect.asVoid(registerAgyAcpProvider(ctx)),
});
