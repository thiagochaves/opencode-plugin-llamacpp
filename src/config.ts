import type { PluginOptions, Provider } from "@opencode/plugin";

export const PLUGIN_ID = "opencode-plugin-llamacpp";
export const DEFAULT_SERVER_URL = "http://127.0.0.1:9931";
export const DEFAULT_PROVIDER_ID = "llama.cpp";
export const DEFAULT_PROVIDER_NAME = "llama.cpp";
export const DEFAULT_ADAPTER_PACKAGE = "@opencode/ai/providers/openai-compatible";
export const DEFAULT_TIMEOUT_MS = 2000;
export const DEFAULT_CONTEXT_LIMIT = 32768;
export const MAX_DEFAULT_OUTPUT_LIMIT = 16384;

export interface ResolvedSettings {
  providerId: string;
  rootUrl: string;
  openAiBaseUrl: string;
  /** Real API key configured by the user (undefined when unauthenticated). */
  apiKey: string | undefined;
  timeoutMs: number;
}

export interface NormalizedUrls {
  rootUrl: string;
  openAiBaseUrl: string;
}

function readNonEmptyString(value: unknown): string | undefined {
  if (typeof value !== "string") return undefined;
  const trimmed = value.trim();
  return trimmed.length > 0 ? trimmed : undefined;
}

function parsePositiveInt(value: unknown): number | undefined {
  if (typeof value === "number" && Number.isFinite(value) && value > 0) {
    return Math.floor(value);
  }
  if (typeof value === "string") {
    const trimmed = value.trim();
    if (/^\d+$/.test(trimmed)) {
      const parsed = Number.parseInt(trimmed, 10);
      if (Number.isFinite(parsed) && parsed > 0) return parsed;
    }
  }
  return undefined;
}

/**
 * Normalizes a user-supplied llama-server URL into:
 * - `rootUrl`: base server URL without trailing slash or `/v1` (used for `/props`, `/v1/models`)
 * - `openAiBaseUrl`: `${rootUrl}/v1` (used by `@opencode/ai/providers/openai-compatible`)
 */
export function normalizeServerUrls(rawUrl: string): NormalizedUrls {
  let candidate = rawUrl.trim();
  if (!/^https?:\/\//i.test(candidate)) {
    candidate = `http://${candidate}`;
  }

  let parsed: URL;
  try {
    parsed = new URL(candidate);
  } catch {
    parsed = new URL(DEFAULT_SERVER_URL);
  }

  let pathname = parsed.pathname.replace(/\/+$/, "");

  if (/\/v1$/i.test(pathname)) {
    pathname = pathname.slice(0, -3).replace(/\/+$/, "");
  }

  const rootUrl = `${parsed.origin}${pathname}`;
  const openAiBaseUrl = `${rootUrl}/v1`;
  return { rootUrl, openAiBaseUrl };
}

export function resolveProviderId(
  pluginOptions?: PluginOptions,
  env: NodeJS.ProcessEnv = process.env,
): string {
  return (
    readNonEmptyString(pluginOptions?.providerId) ??
    readNonEmptyString(env.LLAMA_PROVIDER_ID) ??
    DEFAULT_PROVIDER_ID
  );
}

export function resolveSettings(
  existingProvider: Pick<Provider.Info, "settings"> | undefined,
  pluginOptions?: PluginOptions,
  env: NodeJS.ProcessEnv = process.env,
): ResolvedSettings {
  const providerId = resolveProviderId(pluginOptions, env);

  const rawUrl =
    readNonEmptyString(existingProvider?.settings?.baseURL) ??
    readNonEmptyString(pluginOptions?.baseURL) ??
    readNonEmptyString(pluginOptions?.url) ??
    readNonEmptyString(env.LLAMA_SERVER_URL) ??
    DEFAULT_SERVER_URL;

  const { rootUrl, openAiBaseUrl } = normalizeServerUrls(rawUrl);

  const existingApiKey = existingProvider?.settings?.apiKey;
  const apiKey =
    existingApiKey === false
      ? undefined
      : (readNonEmptyString(existingApiKey) ??
        readNonEmptyString(pluginOptions?.apiKey) ??
        readNonEmptyString(env.LLAMA_API_KEY));

  const timeoutMs =
    parsePositiveInt(pluginOptions?.timeoutMs) ??
    parsePositiveInt(env.LLAMA_TIMEOUT_MS) ??
    DEFAULT_TIMEOUT_MS;

  return {
    providerId,
    rootUrl,
    openAiBaseUrl,
    apiKey,
    timeoutMs,
  };
}
