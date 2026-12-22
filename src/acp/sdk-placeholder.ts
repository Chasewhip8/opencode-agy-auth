// A local package prevents OpenCode from installing an npm fallback if the SDK hook is absent.
const MESSAGE =
  "google-agy-acp models are provided by the opencode-agy-auth plugin. Make sure the plugin is enabled and runs on OpenCode v2.6.6 or newer.";

export function createGoogleAgyAcp(): { languageModel(modelId: string): never } {
  return {
    languageModel(): never {
      throw new Error(MESSAGE);
    },
  };
}

export default createGoogleAgyAcp;
