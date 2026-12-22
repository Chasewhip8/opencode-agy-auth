import { Plugin } from "@opencode/plugin/effect";
import { Effect } from "effect";
import { registerAgyAcpProvider } from "./src/acp/register";

// Keep the plugin ID stable: OpenCode scopes persistent storage by this ID.
export default Plugin.define({
  id: "google-agy",
  effect: (ctx) => Effect.asVoid(registerAgyAcpProvider(ctx)),
});
