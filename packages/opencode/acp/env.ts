import { AGY_ADC_ENV, AGY_API_KEY_ENV, AGY_API_KEY_OVERRIDE_ENV, BRIDGE_TOKEN_ENV, BRIDGE_URL_ENV } from "../constants";

export type AgyCredentials =
  | { method: "gemini-api-key"; apiKey: string }
  | { method: "oauth-personal" | "oauth-business" | "agent-platform"; apiKey?: never };
export type AgyAuthMethod = AgyCredentials["method"];

export function applyAgyAuthEnv(base: NodeJS.ProcessEnv, auth: AgyCredentials): NodeJS.ProcessEnv {
  const env = { ...base };
  if (auth.method === "gemini-api-key") {
    env[AGY_API_KEY_ENV] = auth.apiKey;
    delete env[AGY_API_KEY_OVERRIDE_ENV];
  } else if (auth.method === "agent-platform") {
    env[AGY_ADC_ENV] = "true";
  }
  return env;
}

export function buildAgyEnv(
  base: NodeJS.ProcessEnv,
  auth: AgyCredentials,
  bridge?: { url: string; token: string },
): NodeJS.ProcessEnv {
  const env = applyAgyAuthEnv(base, auth);
  if (bridge) {
    env[BRIDGE_URL_ENV] = bridge.url;
    env[BRIDGE_TOKEN_ENV] = bridge.token;
  } else {
    delete env[BRIDGE_URL_ENV];
    delete env[BRIDGE_TOKEN_ENV];
  }
  return env;
}
