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

Configuration is resolved in the following order (highest precedence first):

1. `opencode.json` `providers["llama.cpp"].settings` (`baseURL`, `apiKey`)
2. Plugin options in `opencode.json` (`url` / `baseURL`, `apiKey`, `providerId`, `timeoutMs`)
3. Environment variables:
   - `LLAMA_SERVER_URL` — server URL, with or without `/v1` (default: `http://127.0.0.1:9931`)
   - `LLAMA_API_KEY` — optional Bearer token when `llama-server` uses `--api-key`
   - `LLAMA_PROVIDER_ID` — OpenCode provider ID (default: `llama.cpp`)
   - `LLAMA_TIMEOUT_MS` — discovery HTTP timeout in milliseconds (default: `2000`)

### Example with custom URL and per-model override

```json
{
  "$schema": "https://opencode.ai/config.json",
  "plugins": [
    "/path/to/opencode-plugin-llamacpp"
  ],
  "providers": {
    "llama.cpp": {
      "settings": {
        "baseURL": "http://127.0.0.1:9931/v1"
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

## Development

```bash
npm run typecheck
npm run build
npm test
```
