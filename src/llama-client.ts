export interface LlamaModelMeta {
  vocab_type?: number;
  n_vocab?: number;
  n_ctx_train?: number;
  n_ctx?: number;
  n_embd?: number;
  n_params?: number;
  size?: number;
}

export interface LlamaModelStatus {
  value?: "loaded" | "loading" | "unloaded" | string;
  args?: string[];
}

export interface LlamaModelEntry {
  id: string;
  object?: string;
  created?: number;
  owned_by?: string;
  meta?: LlamaModelMeta;
  status?: LlamaModelStatus;
  capabilities?: string[];
}

export interface LlamaNativeModelInfo {
  name?: string;
  model?: string;
  capabilities?: string[];
}

export interface LlamaModelsResponse {
  object?: string;
  data?: LlamaModelEntry[];
  models?: LlamaNativeModelInfo[];
}

export interface LlamaPropsResponse {
  role?: string;
  model_path?: string;
  model_alias?: string;
  chat_template?: string;
  default_generation_settings?: {
    n_ctx?: number;
    n_predict?: number;
  };
  modalities?: {
    vision?: boolean;
    audio?: boolean;
  };
}

export interface DiscoveredLlamaModel {
  entry: LlamaModelEntry;
  props?: LlamaPropsResponse;
  capabilities?: string[];
}

export interface DiscoveryResult {
  reachable: boolean;
  isRouter: boolean;
  models: DiscoveredLlamaModel[];
}

export type FetchLike = (
  input: string | URL,
  init?: RequestInit,
) => Promise<Response>;

export interface DiscoveryOptions {
  rootUrl: string;
  apiKey?: string;
  timeoutMs: number;
  fetchImpl?: FetchLike;
}

async function fetchJson<T>(
  url: string,
  options: { apiKey?: string; timeoutMs: number; fetchImpl: FetchLike },
): Promise<T | undefined> {
  const headers: Record<string, string> = {
    Accept: "application/json",
  };
  if (options.apiKey) {
    headers.Authorization = `Bearer ${options.apiKey}`;
  }

  try {
    const response = await options.fetchImpl(url, {
      method: "GET",
      headers,
      signal: AbortSignal.timeout(options.timeoutMs),
    });

    if (!response.ok) {
      return undefined;
    }

    return (await response.json()) as T;
  } catch {
    return undefined;
  }
}

/**
 * Discovers models served by a llama-server instance (single-model or router mode).
 *
 * In router mode, unloaded/loading models are included from `/v1/models` WITHOUT
 * querying `/props?model=<id>`, avoiding accidental model loads during startup.
 */
export async function discoverLlamaModels(
  options: DiscoveryOptions,
): Promise<DiscoveryResult> {
  const fetchImpl = options.fetchImpl ?? fetch;
  const reqOpts = {
    apiKey: options.apiKey,
    timeoutMs: options.timeoutMs,
    fetchImpl,
  };

  const [modelsResp, rootProps] = await Promise.all([
    fetchJson<LlamaModelsResponse>(`${options.rootUrl}/v1/models`, reqOpts),
    fetchJson<LlamaPropsResponse>(`${options.rootUrl}/props`, reqOpts),
  ]);

  if (!modelsResp || !Array.isArray(modelsResp.data)) {
    return { reachable: false, isRouter: false, models: [] };
  }

  const validEntries = modelsResp.data.filter(
    (item): item is LlamaModelEntry =>
      typeof item === "object" &&
      item !== null &&
      typeof item.id === "string" &&
      item.id.trim().length > 0,
  );

  // Build optional lookup for extra capabilities returned in llama-server's extended `models` array
  const nativeCapabilities = new Map<string, string[]>();
  if (Array.isArray(modelsResp.models)) {
    for (const m of modelsResp.models) {
      if (!m || !Array.isArray(m.capabilities)) continue;
      if (typeof m.name === "string") nativeCapabilities.set(m.name, m.capabilities);
      if (typeof m.model === "string") nativeCapabilities.set(m.model, m.capabilities);
    }
  }

  const isRouter =
    rootProps?.role === "router" ||
    validEntries.some((entry) => typeof entry.status?.value === "string");

  if (!isRouter) {
    return {
      reachable: true,
      isRouter: false,
      models: validEntries.map((entry) => ({
        entry,
        props: rootProps,
        capabilities: entry.capabilities ?? nativeCapabilities.get(entry.id),
      })),
    };
  }

  // Router mode: only fetch /props?model=<id> for models that are ALREADY loaded
  const discovered = await Promise.all(
    validEntries.map(async (entry): Promise<DiscoveredLlamaModel> => {
      let modelProps: LlamaPropsResponse | undefined;
      if (entry.status?.value === "loaded") {
        const propsUrl = `${options.rootUrl}/props?model=${encodeURIComponent(entry.id)}`;
        modelProps = await fetchJson<LlamaPropsResponse>(propsUrl, reqOpts);
      }
      return {
        entry,
        props: modelProps,
        capabilities: entry.capabilities ?? nativeCapabilities.get(entry.id),
      };
    }),
  );

  return {
    reachable: true,
    isRouter: true,
    models: discovered,
  };
}
