import type { Plugin } from "@opencode/plugin";
import { createLlamaCppPlugin } from "./plugin.ts";

/**
 * OpenCode v2 plugin that configures llama.cpp (llama-server) as a provider
 * and automatically discovers available models at startup.
 */
const plugin: Plugin.Plugin = createLlamaCppPlugin();

export default plugin;
