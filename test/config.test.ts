import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  DEFAULT_PROVIDER_ID,
  DEFAULT_SERVER_URL,
  DEFAULT_TIMEOUT_MS,
  normalizeServerUrls,
  resolveSettings,
} from "../src/config.ts";

describe("normalizeServerUrls", () => {
  it("normalizes plain root URL", () => {
    assert.deepEqual(normalizeServerUrls("http://127.0.0.1:9931"), {
      rootUrl: "http://127.0.0.1:9931",
      openAiBaseUrl: "http://127.0.0.1:9931/v1",
    });
  });

  it("strips trailing slashes and /v1 segment", () => {
    assert.deepEqual(normalizeServerUrls("http://127.0.0.1:9931/v1/"), {
      rootUrl: "http://127.0.0.1:9931",
      openAiBaseUrl: "http://127.0.0.1:9931/v1",
    });
  });

  it("preserves reverse-proxy subpaths before /v1", () => {
    assert.deepEqual(normalizeServerUrls("https://llm.local/llama/v1"), {
      rootUrl: "https://llm.local/llama",
      openAiBaseUrl: "https://llm.local/llama/v1",
    });
  });

  it("adds http:// when scheme is omitted", () => {
    assert.deepEqual(normalizeServerUrls("127.0.0.1:9931"), {
      rootUrl: "http://127.0.0.1:9931",
      openAiBaseUrl: "http://127.0.0.1:9931/v1",
    });
  });
});

describe("resolveSettings", () => {
  it("uses port 9931 and default settings when nothing is configured", () => {
    const settings = resolveSettings(undefined, undefined, {});
    assert.equal(settings.providerId, DEFAULT_PROVIDER_ID);
    assert.equal(settings.rootUrl, DEFAULT_SERVER_URL);
    assert.equal(settings.openAiBaseUrl, `${DEFAULT_SERVER_URL}/v1`);
    assert.equal(settings.apiKey, undefined);
    assert.equal(settings.timeoutMs, DEFAULT_TIMEOUT_MS);
  });

  it("reads LLAMA_* environment variables", () => {
    const settings = resolveSettings(undefined, undefined, {
      LLAMA_SERVER_URL: "http://192.168.1.50:8080/v1",
      LLAMA_API_KEY: "secret-key",
      LLAMA_PROVIDER_ID: "local-llama",
      LLAMA_TIMEOUT_MS: "4500",
    });
    assert.equal(settings.providerId, "local-llama");
    assert.equal(settings.rootUrl, "http://192.168.1.50:8080");
    assert.equal(settings.openAiBaseUrl, "http://192.168.1.50:8080/v1");
    assert.equal(settings.apiKey, "secret-key");
    assert.equal(settings.timeoutMs, 4500);
  });

  it("prioritizes opencode.json provider settings over pluginOptions and env vars", () => {
    const settings = resolveSettings(
      {
        settings: {
          baseURL: "http://10.0.0.5:9000",
          apiKey: "config-key",
        },
      },
      {
        url: "http://10.0.0.6:9001",
        apiKey: "plugin-key",
        providerId: "custom-llama",
        timeoutMs: 3000,
      },
      {
        LLAMA_SERVER_URL: "http://10.0.0.7:9002",
        LLAMA_API_KEY: "env-key",
        LLAMA_PROVIDER_ID: "env-llama",
        LLAMA_TIMEOUT_MS: "5000",
      },
    );

    assert.equal(settings.providerId, "custom-llama");
    assert.equal(settings.rootUrl, "http://10.0.0.5:9000");
    assert.equal(settings.openAiBaseUrl, "http://10.0.0.5:9000/v1");
    assert.equal(settings.apiKey, "config-key");
    assert.equal(settings.timeoutMs, 3000);
  });

  it("treats apiKey: false as unauthenticated for discovery", () => {
    const settings = resolveSettings(
      { settings: { apiKey: false } },
      undefined,
      { LLAMA_API_KEY: "env-key" },
    );
    assert.equal(settings.apiKey, undefined);
  });
});
