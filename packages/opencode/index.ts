import { Plugin } from "@opencode/plugin/effect";
import { Effect } from "effect";
import { registerProvider } from "./provider/register";

// OpenCode keys persistent storage by this ID, not the provider ID.
export default Plugin.define({
  id: "google-agy",
  effect: (ctx) => Effect.asVoid(registerProvider(ctx)),
});
