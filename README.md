# opencode-plugin-llamacpp

OpenCode v2 plugin that configures `llama.cpp` (`llama-server`) as a provider and automatically discovers its available models at startup.

## Features

- **Zero-config discovery:** Connects to `http://127.0.0.1:9931` by default and registers discovered models under the `llama.cpp` provider using `@opencode/ai/providers/openai-compatible`.
- **Single-model & router mode:** Supports both classic single-model `llama-server` instances and multi-model router mode (`--models-dir` / `--models-preset`). Unloaded router models are registered without triggering a load during startup.
- **Automatic metadata enrichment:** Detects runtime context size (`n_ctx` / `--ctx-size`), output limits, vision/audio modalities (`/props` and `--mmproj`), reasoning models (`reasoning_content`), and filters out embedding/reranker models.
- **User overrides win:** Merges discovered models with any manual settings or per-model overrides in `opencode.json`.
- **Silent offline fallback:** Times out quickly (`2000ms` default) if `llama-server` is offline, keeping any static models and skipping empty provider registration.

## Installation

### Local path (`opencode.json` / `opencode.jsonc`)

Build the plugin:

```bash
npm install
npm run build
```

Then register it in `~/.config/opencode/opencode.json` (or your project's `opencode.json`):

```json
{
  "$schema": "https://opencode.ai/config.json",
  "plugins": [
    "/path/to/opencode-plugin-llamacpp"
  ]
}
```

### npm package

```json
{
  "$schema": "https://opencode.ai/config.json",
  "plugins": [
    "opencode-plugin-llamacpp"
  ]
}
```

## Configuration

No configuration is required if your `llama-server` is running locally on the default port (`http://127.0.0.1:9931`). Adding the plugin to `plugins` in `opencode.json` is enough.

### Settings Reference

| Setting | `providers.<id>.settings` | Plugin `options` | Environment Variable | Default | Description |
| --- | --- | --- | --- | --- | --- |
| Server URL | `baseURL` | `url` or `baseURL` | `LLAMA_SERVER_URL` | `http://127.0.0.1:9931` | Base URL of `llama-server`, with or without `/v1`. Normalized automatically (`/props` and `/v1/models` are queried from the root; `/v1` is appended for OpenAI-compatible inference). |
| API key | `apiKey` | `apiKey` | `LLAMA_API_KEY` | *(none)* | Optional Bearer token if `llama-server` was started with `--api-key`. Sent on both discovery requests and inference requests. When omitted (or set to `false`), no `Authorization` header is sent. |
| Provider ID | — | `providerId` | `LLAMA_PROVIDER_ID` | `llama.cpp` | Provider key registered in OpenCode (referenced as `<providerId>/<modelId>`). |
| Discovery timeout | — | `timeoutMs` | `LLAMA_TIMEOUT_MS` | `2000` | HTTP timeout (in ms) for startup discovery requests. Keeps OpenCode startup fast when `llama-server` is offline. |

### Precedence

Each setting is resolved from highest to lowest priority:

1. **`providers.<providerId>.settings`** in `opencode.json` (`baseURL`, `apiKey`)
2. **Plugin `options`** on the plugin entry in `opencode.json` (`url` / `baseURL`, `apiKey`, `providerId`, `timeoutMs`)
3. **Environment variables** (`LLAMA_SERVER_URL`, `LLAMA_API_KEY`, `LLAMA_PROVIDER_ID`, `LLAMA_TIMEOUT_MS`)
4. **Built-in defaults** (`http://127.0.0.1:9931`, provider ID `llama.cpp`, timeout `2000ms`, unauthenticated)

> **Note:** `providerId` is resolved first (from plugin `options`, then `LLAMA_PROVIDER_ID`, then `"llama.cpp"`) so the plugin knows which `providers.<providerId>` block in `opencode.json` to read and merge with.

### Examples

#### 1. Configure via plugin `options` in `opencode.json`

Use the OpenCode v2 object entry format (`{ "package", "options" }`) to keep all plugin settings in one place:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "plugins": [
    {
      "package": "opencode-plugin-llamacpp",
      "options": {
        "url": "http://127.0.0.1:8080",
        "apiKey": "my-local-secret",
        "providerId": "llama.cpp",
        "timeoutMs": 3000
      }
    }
  ]
}
```

#### 2. Configure via environment variables

Useful when switching servers per shell session, container, or remote machine without editing `opencode.json`:

```bash
export LLAMA_SERVER_URL="http://192.168.1.50:9931"
export LLAMA_API_KEY="my-local-secret"
export LLAMA_TIMEOUT_MS="3000"
```

#### 3. Override provider settings or individual models in `opencode.json`

Any fields you define under `providers["llama.cpp"]` take precedence over auto-discovered values, and static models you list are preserved even when `llama-server` is offline. Use the exact model `id` returned by `llama-server` `/v1/models` as the key:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "plugins": [
    "opencode-plugin-llamacpp"
  ],
  "providers": {
    "llama.cpp": {
      "name": "Local GPU Box",
      "settings": {
        "baseURL": "http://127.0.0.1:9931/v1",
        "timeout": false
      },
      "models": {
        "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:Q4_K_M": {
          "name": "Qwen3 Coder 30B",
          "limit": {
            "context": 131072,
            "output": 16384
          }
        }
      }
    }
  }
}
```

### How Discovery Works

- **Single-model mode:** Queries `/v1/models` and `/props` in parallel to read runtime `n_ctx`, `n_predict`, `modalities` (`vision`/`audio`), and `chat_template`.
- **Router mode (`role: "router"`):** Registers both loaded and unloaded models from `/v1/models`. Only already-loaded models are queried via `/props?model=<id>`; unloaded models are inspected via `status.args` and `meta` so startup never triggers unintended model loads.
- **Filtering & naming:** Embedding and reranker models (`--embedding`, `--reranking`, or common embedding/reranker names) are skipped. Model keys stay verbatim (required for router mode), while filesystem paths like `/models/Qwen3-30B-Q4_K_M.gguf` have their directory and `.gguf` suffix stripped for display.
- **Offline fallback:** If `llama-server` is unreachable or times out, startup continues silently without errors—static models in `opencode.json` remain intact, and no empty provider is created.

## Development

```bash
npm run typecheck
npm run build
npm test
```
