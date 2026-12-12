import type { Model, Plugin, Provider } from "@opencode/plugin";
import {
  DEFAULT_ADAPTER_PACKAGE,
  DEFAULT_PROVIDER_NAME,
  PLUGIN_ID,
  resolveProviderId,
  resolveSettings,
} from "./config.ts";
import { discoverLlamaModels, type FetchLike } from "./llama-client.ts";
import {
  isEmbeddingOrReranker,
  mapModelToOpenCode,
  mergeModelInfo,
} from "./mapper.ts";

export interface PluginDependencies {
  fetchImpl?: FetchLike;
  env?: NodeJS.ProcessEnv;
}

async function tryReadExistingProvider(
  ctx: Plugin.Context,
  providerId: string,
): Promise<Pick<Provider.Info, "settings"> | undefined> {
  if (typeof ctx.provider?.get !== "function") return undefined;

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 300);
  try {
    const response = await ctx.provider.get(
      {
        providerID: providerId,
        ...(ctx.location?.directory
          ? { location: { directory: ctx.location.directory } }
          : {}),
      },
      { signal: controller.signal },
    );
    return response?.data as Pick<Provider.Info, "settings"> | undefined;
  } catch {
    return undefined;
  } finally {
    clearTimeout(timer);
  }
}

export function createLlamaCppPlugin(
  deps: PluginDependencies = {},
): Plugin.Plugin {
  const env = deps.env ?? process.env;

  return {
    id: PLUGIN_ID,
    async setup(ctx: Plugin.Context): Promise<void> {
      const providerId = resolveProviderId(ctx.options, env);
      const existingProvider = await tryReadExistingProvider(ctx, providerId);
      const settings = resolveSettings(existingProvider, ctx.options, env);

      const discovery = await discoverLlamaModels({
        rootUrl: settings.rootUrl,
        apiKey: settings.apiKey,
        timeoutMs: settings.timeoutMs,
        fetchImpl: deps.fetchImpl,
      });

      // Fail silently when llama-server is unreachable: keep any static config
      // untouched and skip registering an empty provider.
      if (!discovery.reachable) {
        return;
      }

      const discoveredModels: Model.Info[] = [];
      for (const model of discovery.models) {
        if (isEmbeddingOrReranker(model)) {
          continue;
        }
        discoveredModels.push(mapModelToOpenCode(model, providerId));
      }

      if (discoveredModels.length === 0) {
        return;
      }

      await ctx.provider.transform((editor) => {
        const existing = editor.get(providerId);

        if (!existing) {
          editor.add({
            info: {
              id: providerId as Provider.ID,
              name: DEFAULT_PROVIDER_NAME,
              activation: "enabled",
              package: DEFAULT_ADAPTER_PACKAGE,
              settings: {
                baseURL: settings.openAiBaseUrl,
                apiKey: settings.apiKey ?? false,
              },
            },
            models: discoveredModels,
          });
          return;
        }

        editor.update(providerId, (provider) => {
          if (!provider.name || provider.name === providerId) {
            provider.name = DEFAULT_PROVIDER_NAME;
          }
          if (!provider.package) {
            provider.package = DEFAULT_ADAPTER_PACKAGE;
          }
          if (provider.activation === "auto") {
            provider.activation = "enabled";
          }
          provider.settings = {
            ...provider.settings,
            baseURL: settings.openAiBaseUrl,
            apiKey:
              provider.settings?.apiKey !== undefined
                ? provider.settings.apiKey
                : (settings.apiKey ?? false),
          };
        });

        const mergedById = new Map<string, Model.Info>(existing.models);
        for (const discovered of discoveredModels) {
          const existingModel = existing.models.get(discovered.id);
          mergedById.set(
            discovered.id,
            existingModel
              ? mergeModelInfo(discovered, existingModel)
              : discovered,
          );
        }
        editor.models.set(providerId, Array.from(mergedById.values()));
      });
    },
  };
}
