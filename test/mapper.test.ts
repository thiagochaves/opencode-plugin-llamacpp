import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  formatModelName,
  isEmbeddingOrReranker,
  mapModelToOpenCode,
  mergeModelInfo,
  parseArgsFlags,
} from "../src/mapper.ts";

describe("formatModelName", () => {
  it("strips directory path and .gguf extension for Unix paths", () => {
    assert.equal(
      formatModelName("/home/user/models/Qwen3-Coder-30B-Q4_K_M.gguf"),
      "Qwen3-Coder-30B-Q4_K_M",
    );
  });

  it("strips directory path and .gguf extension for relative & Windows paths", () => {
    assert.equal(
      formatModelName("models/llama-3.1-8b-instruct.gguf"),
      "llama-3.1-8b-instruct",
    );
    assert.equal(
      formatModelName("C:\\models\\Gemma-3-12B.GGUF"),
      "Gemma-3-12B",
    );
  });

  it("preserves friendly aliases and HuggingFace repo specs", () => {
    assert.equal(formatModelName("qwen3-local"), "qwen3-local");
    assert.equal(
      formatModelName("unsloth/Qwen3-Coder-30B-A3B-GGUF:Q4_K_M"),
      "unsloth/Qwen3-Coder-30B-A3B-GGUF:Q4_K_M",
    );
  });
});

describe("parseArgsFlags", () => {
  it("parses space-separated and equals-separated llama-server args", () => {
    const parsed = parseArgsFlags([
      "llama-server",
      "--ctx-size",
      "65536",
      "-n=4096",
      "--mmproj",
      "/models/mmproj.gguf",
      "--reasoning-format=deepseek",
    ]);

    assert.equal(parsed.ctxSize, 65536);
    assert.equal(parsed.nPredict, 4096);
    assert.equal(parsed.hasMmproj, true);
    assert.equal(parsed.reasoningFormat, "deepseek");
    assert.equal(parsed.isEmbedding, false);
    assert.equal(parsed.isReranker, false);
  });

  it("detects embedding and reranking flags", () => {
    assert.equal(parseArgsFlags(["--embedding"]).isEmbedding, true);
    assert.equal(parseArgsFlags(["--reranking"]).isReranker, true);
  });
});

describe("isEmbeddingOrReranker", () => {
  it("identifies embedding and reranker models by flags, capabilities, or name", () => {
    assert.equal(
      isEmbeddingOrReranker({
        entry: {
          id: "my-model",
          status: { value: "unloaded", args: ["--embedding"] },
        },
      }),
      true,
    );
    assert.equal(
      isEmbeddingOrReranker({
        entry: { id: "/models/nomic-embed-text-v1.5.Q8_0.gguf" },
      }),
      true,
    );
    assert.equal(
      isEmbeddingOrReranker({
        entry: { id: "bge-reranker-v2-m3.gguf" },
      }),
      true,
    );
    assert.equal(
      isEmbeddingOrReranker({
        entry: { id: "bge-large-en-v1.5" },
      }),
      true,
    );
    assert.equal(
      isEmbeddingOrReranker({
        entry: { id: "custom-vec" },
        capabilities: ["embedding"],
      }),
      true,
    );
  });

  it("does not filter out chat or coding models", () => {
    assert.equal(
      isEmbeddingOrReranker({
        entry: { id: "/models/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf" },
      }),
      false,
    );
    assert.equal(
      isEmbeddingOrReranker({
        entry: { id: "unsloth/gemma-3-27b-it-GGUF:Q4_K_M" },
      }),
      false,
    );
  });
});

describe("mapModelToOpenCode", () => {
  it("prefers runtime n_ctx from /props over meta.n_ctx_train", () => {
    const mapped = mapModelToOpenCode(
      {
        entry: {
          id: "/models/DeepSeek-R1-Distill-Qwen-14B-Q4_K_M.gguf",
          created: 1735142223,
          meta: { n_ctx_train: 131072 },
        },
        props: {
          default_generation_settings: { n_ctx: 32768, n_predict: -1 },
          modalities: { vision: true, audio: false },
          chat_template: "{% if enable_thinking %}<think>{% endif %}",
        },
      },
      "llama.cpp",
    );

    assert.equal(mapped.id, "/models/DeepSeek-R1-Distill-Qwen-14B-Q4_K_M.gguf");
    assert.equal(
      mapped.modelID,
      "/models/DeepSeek-R1-Distill-Qwen-14B-Q4_K_M.gguf",
    );
    assert.equal(mapped.providerID, "llama.cpp");
    assert.equal(mapped.name, "DeepSeek-R1-Distill-Qwen-14B-Q4_K_M");
    assert.equal(mapped.type, "chat");
    assert.equal(mapped.status, "active");
    assert.equal(mapped.enabled, true);
    assert.deepEqual(mapped.compatibility, {
      reasoningField: "reasoning_content",
    });
    assert.deepEqual(mapped.capabilities, {
      tools: true,
      input: ["text", "image"],
      output: ["text"],
      temperature: true,
    });
    assert.deepEqual(mapped.cost, [
      { input: 0, output: 0, cache: { read: 0, write: 0 } },
    ]);
    assert.deepEqual(mapped.limit, { context: 32768, output: 16384 });
    assert.deepEqual(mapped.time, { released: 1735142223000 });
  });

  it("uses status.args for unloaded router models and caps output at context", () => {
    const mapped = mapModelToOpenCode(
      {
        entry: {
          id: "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:Q4_K_M",
          meta: { n_ctx_train: 262144 },
          status: {
            value: "unloaded",
            args: ["llama-server", "-c", "8192", "--mmproj", "mmproj.gguf"],
          },
        },
      },
      "llama.cpp",
    );

    assert.equal(
      mapped.name,
      "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:Q4_K_M",
    );
    assert.equal(mapped.compatibility, undefined);
    assert.deepEqual(mapped.limit, { context: 8192, output: 8192 });
    assert.deepEqual(mapped.capabilities, {
      tools: true,
      input: ["text", "image"],
      output: ["text"],
      temperature: true,
    });
  });

  it("deep-merges user overrides from existing Model.Info", () => {
    const discovered = mapModelToOpenCode(
      {
        entry: { id: "qwen3-32b", meta: { n_ctx_train: 40960 } },
      },
      "llama.cpp",
    );

    const override = {
      ...discovered,
      name: "My Qwen3",
      capabilities: {
        ...discovered.capabilities,
        tools: false,
      },
      limit: { context: 65536, output: 8192 },
      settings: { reasoningEffort: "high" },
    };

    const merged = mergeModelInfo(discovered, override);

    assert.equal(merged.name, "My Qwen3");
    assert.equal(merged.capabilities.tools, false);
    assert.deepEqual(merged.compatibility, {
      reasoningField: "reasoning_content",
    });
    assert.deepEqual(merged.limit, { context: 65536, output: 8192 });
    assert.deepEqual(merged.settings, { reasoningEffort: "high" });
  });
});
