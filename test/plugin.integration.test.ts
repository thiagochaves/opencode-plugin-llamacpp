import assert from "node:assert/strict";
import { describe, it } from "node:test";
import type { Model, Plugin, PluginOptions, Provider } from "@opencode/plugin";
import type {
  ProviderEditor,
  ProviderRecord,
} from "@opencode/plugin/promise/provider";
import defaultPlugin from "../src/index.ts";
import type { FetchLike } from "../src/llama-client.ts";
import { createLlamaCppPlugin } from "../src/plugin.ts";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

interface MockHostState {
  providers: Map<
    string,
    {
      info: Provider.Info;
      models: Map<string, Model.Info>;
    }
  >;
  transformCount: number;
}

function createMockContext(opts?: {
  options?: PluginOptions;
  initialProviders?: Array<{
    info: Provider.Info;
    models?: readonly Model.Info[];
  }>;
}): { ctx: Plugin.Context; state: MockHostState } {
  const state: MockHostState = {
    providers: new Map(),
    transformCount: 0,
  };

  for (const p of opts?.initialProviders ?? []) {
    const models = new Map<string, Model.Info>();
    for (const m of p.models ?? []) {
      models.set(m.id, m);
    }
    state.providers.set(p.info.id, {
      info: structuredClone(p.info),
      models,
    });
  }

  const makeRecord = (id: string): ProviderRecord | undefined => {
    const found = state.providers.get(id);
    if (!found) return undefined;
    return {
      provider: found.info,
      models: new Map(found.models),
    };
  };

  const editor: ProviderEditor = {
    list() {
      return Array.from(state.providers.keys())
        .map((id) => makeRecord(id))
        .filter((r): r is ProviderRecord => r !== undefined);
    },
    get(providerID) {
      return makeRecord(providerID);
    },
    add(input) {
      const models = new Map<string, Model.Info>();
      for (const m of input.models) {
        models.set(m.id, structuredClone(m));
      }
      state.providers.set(input.info.id, {
        info: structuredClone(input.info),
        models,
      });
    },
    update(providerID, updateFn) {
      const found = state.providers.get(providerID);
      if (!found) return;
      updateFn(found.info as Parameters<typeof updateFn>[0]);
    },
    remove(providerID) {
      state.providers.delete(providerID);
    },
    models: {
      set(providerID, models) {
        const found = state.providers.get(providerID);
        if (!found) return;
        found.models = new Map(models.map((m) => [m.id, structuredClone(m)]));
      },
      update(providerID, modelID, updateFn) {
        const model = state.providers.get(providerID)?.models.get(modelID);
        if (!model) return;
        updateFn(model as Parameters<typeof updateFn>[0]);
      },
      remove(providerID, modelID) {
        state.providers.get(providerID)?.models.delete(modelID);
      },
    },
  };

  const ctx = {
    options: opts?.options ?? {},
    location: { directory: "/tmp/test-project" },
    provider: {
      get: async (input: { providerID: string }) => {
        const found = state.providers.get(input.providerID);
        if (!found) {
          throw new Error(`Provider not found: ${input.providerID}`);
        }
        return {
          location: { directory: "/tmp/test-project" },
          data: structuredClone(found.info),
        };
      },
      list: async () => ({
        location: { directory: "/tmp/test-project" },
        data: Array.from(state.providers.values()).map((p) =>
          structuredClone(p.info),
        ),
      }),
      transform: async (callback: (e: ProviderEditor) => void) => {
        state.transformCount += 1;
        callback(editor);
        return { dispose: async () => {} };
      },
      reload: async () => {},
    },
  } as unknown as Plugin.Context;

  return { ctx, state };
}

describe("LlamaCppPlugin OpenCode v2 integration", () => {
  it("exports a valid OpenCode v2 default definition with id and setup", () => {
    assert.equal(typeof defaultPlugin, "object");
    assert.equal(defaultPlugin.id, "opencode-plugin-llamacpp");
    assert.equal(typeof defaultPlugin.setup, "function");
  });

  it("discovers models from a classic single-model llama-server", async () => {
    const requests: string[] = [];
    const fetchImpl: FetchLike = async (input) => {
      const url = String(input);
      requests.push(url);

      if (url === "http://127.0.0.1:9931/v1/models") {
        return jsonResponse({
          object: "list",
          data: [
            {
              id: "/models/qwen2.5-coder-32b-instruct-q4_k_m.gguf",
              object: "model",
              owned_by: "llamacpp",
              meta: { n_ctx_train: 131072 },
            },
          ],
        });
      }

      if (url === "http://127.0.0.1:9931/props") {
        return jsonResponse({
          model_path: "/models/qwen2.5-coder-32b-instruct-q4_k_m.gguf",
          default_generation_settings: { n_ctx: 65536, n_predict: -1 },
          modalities: { vision: false, audio: false },
          chat_template: "{% for message in messages %}...{% endfor %}",
        });
      }

      return new Response("Not Found", { status: 404 });
    };

    const plugin = createLlamaCppPlugin({ fetchImpl, env: {} });
    const { ctx, state } = createMockContext();

    await plugin.setup(ctx);

    assert.deepEqual(requests.sort(), [
      "http://127.0.0.1:9931/props",
      "http://127.0.0.1:9931/v1/models",
    ]);

    const provider = state.providers.get("llama.cpp");
    assert.ok(provider);
    assert.equal(provider.info.id, "llama.cpp");
    assert.equal(provider.info.name, "llama.cpp");
    assert.equal(provider.info.activation, "enabled");
    assert.equal(
      provider.info.package,
      "@opencode/ai/providers/openai-compatible",
    );
    assert.equal(provider.info.settings?.baseURL, "http://127.0.0.1:9931/v1");
    assert.equal(provider.info.settings?.apiKey, false);

    const model = provider.models.get(
      "/models/qwen2.5-coder-32b-instruct-q4_k_m.gguf",
    );
    assert.ok(model);
    assert.equal(model.name, "qwen2.5-coder-32b-instruct-q4_k_m");
    assert.equal(model.capabilities.tools, true);
    assert.deepEqual(model.capabilities.input, ["text"]);
    assert.equal(model.compatibility, undefined);
    assert.deepEqual(model.limit, { context: 65536, output: 16384 });
  });

  it("handles router mode without waking unloaded models and skips embeddings", async () => {
    const requests: string[] = [];
    const fetchImpl: FetchLike = async (input) => {
      const url = String(input);
      requests.push(url);

      if (url === "http://127.0.0.1:9931/props") {
        return jsonResponse({ role: "router", max_instances: 2 });
      }

      if (url === "http://127.0.0.1:9931/v1/models") {
        return jsonResponse({
          object: "list",
          data: [
            {
              id: "unsloth/gemma-3-12b-it-GGUF:Q4_K_M",
              status: { value: "loaded", args: ["--ctx-size", "32768"] },
            },
            {
              id: "/models/Qwen3-30B-A3B-Q4_K_M.gguf",
              meta: { n_ctx_train: 40960 },
              status: { value: "unloaded", args: ["--ctx-size", "49152"] },
            },
            {
              id: "/models/nomic-embed-text-v1.5.gguf",
              status: { value: "unloaded", args: ["--embedding"] },
            },
            {
              id: "bge-reranker-v2-m3",
              status: { value: "unloaded" },
            },
          ],
        });
      }

      if (
        url ===
        "http://127.0.0.1:9931/props?model=unsloth%2Fgemma-3-12b-it-GGUF%3AQ4_K_M"
      ) {
        return jsonResponse({
          default_generation_settings: { n_ctx: 32768, n_predict: 8192 },
          modalities: { vision: true },
          chat_template: "...",
        });
      }

      return new Response("Unexpected request: " + url, { status: 500 });
    };

    const plugin = createLlamaCppPlugin({ fetchImpl, env: {} });
    const { ctx, state } = createMockContext();

    await plugin.setup(ctx);

    // Must NOT call /props?model= for unloaded models
    assert.deepEqual(requests.sort(), [
      "http://127.0.0.1:9931/props",
      "http://127.0.0.1:9931/props?model=unsloth%2Fgemma-3-12b-it-GGUF%3AQ4_K_M",
      "http://127.0.0.1:9931/v1/models",
    ]);

    const models = state.providers.get("llama.cpp")?.models;
    assert.ok(models);
    assert.deepEqual(Array.from(models.keys()).sort(), [
      "/models/Qwen3-30B-A3B-Q4_K_M.gguf",
      "unsloth/gemma-3-12b-it-GGUF:Q4_K_M",
    ]);

    const loaded = models.get("unsloth/gemma-3-12b-it-GGUF:Q4_K_M");
    assert.deepEqual(loaded?.limit, { context: 32768, output: 8192 });
    assert.deepEqual(loaded?.capabilities.input, ["text", "image"]);

    const unloaded = models.get("/models/Qwen3-30B-A3B-Q4_K_M.gguf");
    assert.equal(unloaded?.name, "Qwen3-30B-A3B-Q4_K_M");
    assert.deepEqual(unloaded?.compatibility, {
      reasoningField: "reasoning_content",
    });
    assert.deepEqual(unloaded?.limit, { context: 49152, output: 16384 });
  });

  it("sends Bearer auth header when API key is configured and merges existing provider overrides", async () => {
    const authHeaders: Array<string | null> = [];
    const fetchImpl: FetchLike = async (input, init) => {
      const headers = new Headers(init?.headers);
      authHeaders.push(headers.get("authorization"));
      const url = String(input);

      if (url === "http://10.0.0.2:8080/v1/models") {
        return jsonResponse({
          data: [{ id: "my-coder", meta: { n_ctx_train: 32768 } }],
        });
      }
      if (url === "http://10.0.0.2:8080/props") {
        return jsonResponse({
          default_generation_settings: { n_ctx: 32768 },
        });
      }
      return new Response("Not Found", { status: 404 });
    };

    const existingModel: Model.Info = {
      id: "my-coder" as Model.ID,
      modelID: "my-coder" as Model.ID,
      providerID: "llama.cpp" as Provider.ID,
      name: "Custom Display Name",
      capabilities: { tools: true, input: ["text"], output: ["text"] },
      variants: [],
      time: { released: 0 },
      cost: [],
      status: "active",
      enabled: true,
      limit: { context: 131072, output: 16384 },
    };

    const staticFallback: Model.Info = {
      id: "static-fallback" as Model.ID,
      modelID: "static-fallback" as Model.ID,
      providerID: "llama.cpp" as Provider.ID,
      name: "Static Fallback",
      capabilities: { tools: true, input: ["text"], output: ["text"] },
      variants: [],
      time: { released: 0 },
      cost: [],
      status: "active",
      enabled: true,
      limit: { context: 32768, output: 8192 },
    };

    const { ctx, state } = createMockContext({
      initialProviders: [
        {
          info: {
            id: "llama.cpp" as Provider.ID,
            name: "My GPU Box",
            activation: "auto",
            package: "",
            settings: {
              baseURL: "http://10.0.0.2:8080",
              timeout: false,
            },
          },
          models: [existingModel, staticFallback],
        },
      ],
    });

    const plugin = createLlamaCppPlugin({
      fetchImpl,
      env: { LLAMA_API_KEY: "env-secret" },
    });

    await plugin.setup(ctx);

    assert.deepEqual(authHeaders, ["Bearer env-secret", "Bearer env-secret"]);

    const provider = state.providers.get("llama.cpp");
    assert.ok(provider);
    assert.equal(provider.info.name, "My GPU Box");
    assert.equal(provider.info.activation, "enabled");
    assert.equal(
      provider.info.package,
      "@opencode/ai/providers/openai-compatible",
    );
    assert.equal(provider.info.settings?.baseURL, "http://10.0.0.2:8080/v1");
    assert.equal(provider.info.settings?.apiKey, "env-secret");
    assert.equal(provider.info.settings?.timeout, false);

    assert.equal(provider.models.get("my-coder")?.name, "Custom Display Name");
    assert.deepEqual(provider.models.get("my-coder")?.limit, {
      context: 131072,
      output: 16384,
    });
    assert.equal(
      provider.models.get("static-fallback")?.name,
      "Static Fallback",
    );
  });

  it("fails silently when llama-server is unreachable without registering an empty provider", async () => {
    const fetchImpl: FetchLike = async () => {
      throw new TypeError("fetch failed: ECONNREFUSED");
    };

    const plugin = createLlamaCppPlugin({ fetchImpl, env: {} });
    const { ctx, state } = createMockContext();

    await plugin.setup(ctx);

    assert.equal(state.transformCount, 0);
    assert.equal(state.providers.size, 0);
  });

  it("preserves static opencode.json models when llama-server is offline", async () => {
    const fetchImpl: FetchLike = async () => {
      throw new TypeError("fetch failed: ECONNREFUSED");
    };

    const staticModel: Model.Info = {
      id: "manual-model" as Model.ID,
      modelID: "manual-model" as Model.ID,
      providerID: "llama.cpp" as Provider.ID,
      name: "Manual Model",
      capabilities: { tools: true, input: ["text"], output: ["text"] },
      variants: [],
      time: { released: 0 },
      cost: [],
      status: "active",
      enabled: true,
      limit: { context: 32768, output: 8192 },
    };

    const { ctx, state } = createMockContext({
      initialProviders: [
        {
          info: {
            id: "llama.cpp" as Provider.ID,
            name: "llama.cpp",
            activation: "enabled",
            package: "@opencode/ai/providers/openai-compatible",
            settings: { baseURL: "http://127.0.0.1:9931/v1" },
          },
          models: [staticModel],
        },
      ],
    });

    const plugin = createLlamaCppPlugin({ fetchImpl, env: {} });
    await plugin.setup(ctx);

    assert.equal(state.transformCount, 0);
    assert.deepEqual(
      Array.from(state.providers.get("llama.cpp")?.models.keys() ?? []),
      ["manual-model"],
    );
  });

  it("aborts cleanly on slow server using LLAMA_TIMEOUT_MS", async () => {
    const fetchImpl: FetchLike = async (_input, init) => {
      return await new Promise<Response>((_resolve, reject) => {
        init?.signal?.addEventListener("abort", () => {
          reject(init.signal?.reason ?? new Error("Aborted"));
        });
      });
    };

    const plugin = createLlamaCppPlugin({
      fetchImpl,
      env: { LLAMA_TIMEOUT_MS: "50" },
    });
    const { ctx, state } = createMockContext();

    const start = Date.now();
    await plugin.setup(ctx);
    const elapsed = Date.now() - start;

    assert.ok(elapsed < 1000, `Expected quick abort, took ${elapsed}ms`);
    assert.equal(state.transformCount, 0);
    assert.equal(state.providers.size, 0);
  });
});
