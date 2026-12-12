import type { Model, Provider } from "@opencode/plugin";
import {
  DEFAULT_CONTEXT_LIMIT,
  MAX_DEFAULT_OUTPUT_LIMIT,
} from "./config.ts";
import type { DiscoveredLlamaModel } from "./llama-client.ts";

export interface ParsedLlamaArgs {
  ctxSize?: number;
  nPredict?: number;
  hasMmproj: boolean;
  isEmbedding: boolean;
  isReranker: boolean;
  reasoningFormat?: string;
  reasoningBudget?: number;
}

function parsePositiveNumber(value: unknown): number | undefined {
  if (typeof value === "number" && Number.isFinite(value) && value > 0) {
    return Math.floor(value);
  }
  if (typeof value === "string" && /^\d+$/.test(value.trim())) {
    const parsed = Number.parseInt(value.trim(), 10);
    if (Number.isFinite(parsed) && parsed > 0) return parsed;
  }
  return undefined;
}

function parseInteger(value: unknown): number | undefined {
  if (typeof value === "number" && Number.isFinite(value)) {
    return Math.trunc(value);
  }
  if (typeof value === "string" && /^-?\d+$/.test(value.trim())) {
    const parsed = Number.parseInt(value.trim(), 10);
    if (Number.isFinite(parsed)) return parsed;
  }
  return undefined;
}

export function parseArgsFlags(args?: string[]): ParsedLlamaArgs {
  const result: ParsedLlamaArgs = {
    hasMmproj: false,
    isEmbedding: false,
    isReranker: false,
  };

  if (!Array.isArray(args)) return result;

  for (let i = 0; i < args.length; i++) {
    const raw = args[i];
    if (typeof raw !== "string") continue;

    let flag = raw;
    let inlineValue: string | undefined;
    const eqIndex = raw.indexOf("=");
    if (eqIndex > 0) {
      flag = raw.slice(0, eqIndex);
      inlineValue = raw.slice(eqIndex + 1);
    }

    const consumeValue = (): string | undefined => {
      if (inlineValue !== undefined) return inlineValue;
      const next = args[i + 1];
      if (typeof next === "string" && !next.startsWith("-")) {
        i += 1;
        return next;
      }
      return undefined;
    };

    switch (flag) {
      case "-c":
      case "--ctx-size":
      case "--ctx_size": {
        const parsed = parsePositiveNumber(consumeValue());
        if (parsed !== undefined) result.ctxSize = parsed;
        break;
      }
      case "-n":
      case "--predict":
      case "--n-predict":
      case "--n_predict": {
        const parsed = parseInteger(consumeValue());
        if (parsed !== undefined) result.nPredict = parsed;
        break;
      }
      case "--mmproj":
      case "--mmproj-url":
      case "--mmproj-hf": {
        consumeValue();
        result.hasMmproj = true;
        break;
      }
      case "--embedding":
      case "--embeddings": {
        result.isEmbedding = true;
        break;
      }
      case "--reranking":
      case "--rerank": {
        result.isReranker = true;
        break;
      }
      case "--reasoning-format":
      case "--reasoning_format": {
        const val = consumeValue();
        if (val !== undefined) result.reasoningFormat = val;
        break;
      }
      case "--reasoning-budget":
      case "--reasoning_budget": {
        const parsed = parseInteger(consumeValue());
        if (parsed !== undefined) result.reasoningBudget = parsed;
        break;
      }
      default:
        break;
    }
  }

  return result;
}

const EMBEDDING_OR_RERANKER_NAME_RE =
  /(?:^|[/\\_.:\s-])(?:embed(?:ding|dings)?|rerank(?:er|ing)?|cross-encoder|bge-(?:small|base|large|m3|reranker)|e5-(?:small|base|large|mistral)|gte-(?:small|base|large|qwen)|all-minilm)(?:$|[/\\_.:\s-])/i;

export function isEmbeddingOrReranker(
  model: DiscoveredLlamaModel,
  flags: ParsedLlamaArgs = parseArgsFlags(model.entry.status?.args),
): boolean {
  if (flags.isEmbedding || flags.isReranker) {
    return true;
  }

  if (Array.isArray(model.capabilities) && model.capabilities.length > 0) {
    const caps = new Set(model.capabilities.map((c) => c.toLowerCase()));
    const hasNonChat =
      caps.has("embedding") ||
      caps.has("embeddings") ||
      caps.has("reranking") ||
      caps.has("rerank");
    const hasChat =
      caps.has("completion") || caps.has("chat") || caps.has("tools");
    if (hasNonChat && !hasChat) {
      return true;
    }
  }

  const displayName = formatModelName(model.entry.id);
  return (
    EMBEDDING_OR_RERANKER_NAME_RE.test(displayName) ||
    EMBEDDING_OR_RERANKER_NAME_RE.test(model.entry.id)
  );
}

/**
 * Prettifies a llama-server model ID for display:
 * - Strips directory prefix and `.gguf` extension for filesystem paths / GGUF filenames.
 * - Preserves friendly aliases and HuggingFace repo specs (e.g. `org/repo:Q4_K_M`).
 */
export function formatModelName(id: string): string {
  const trimmed = id.trim();
  const isGguf = /\.gguf$/i.test(trimmed);
  const looksLikePath =
    isGguf ||
    trimmed.startsWith("/") ||
    trimmed.startsWith("./") ||
    trimmed.startsWith("../") ||
    trimmed.startsWith("~/") ||
    trimmed.includes("\\") ||
    /^[a-zA-Z]:[\\/]/.test(trimmed);

  if (!looksLikePath) {
    return trimmed;
  }

  const normalized = trimmed.replace(/\\/g, "/");
  const lastSlash = normalized.lastIndexOf("/");
  const base = lastSlash >= 0 ? normalized.slice(lastSlash + 1) : normalized;
  const withoutExt = base.replace(/\.gguf$/i, "");
  return withoutExt.length > 0 ? withoutExt : trimmed;
}

const REASONING_TEMPLATE_RE =
  /<think>|<\/think>|<\|thought\|>|reasoning_content|enable_thinking/i;

const REASONING_NAME_RE =
  /(?:^|[/\\_.:\s-])(?:deepseek-r1|r1-distill|qwq|qwen3(?:\.\d+)?|thinking|reasoner|gpt-oss|magistral|cogito|minimax-m[12]|glm-4\.[5-9]|glm-5)(?:$|[/\\_.:\s-])/i;

const NON_THINKING_VARIANT_RE =
  /(?:^|[/\\_.:\s-])(?:qwen3-coder|instruct)(?:$|[/\\_.:\s-])/i;

export function detectReasoning(
  model: DiscoveredLlamaModel,
  flags: ParsedLlamaArgs,
): boolean {
  if (flags.reasoningFormat !== undefined) {
    if (flags.reasoningFormat.toLowerCase() === "none") return false;
    return true;
  }

  if (flags.reasoningBudget !== undefined) {
    if (flags.reasoningBudget === 0) return false;
    if (flags.reasoningBudget > 0 || flags.reasoningBudget === -1) return true;
  }

  if (Array.isArray(model.capabilities)) {
    const caps = model.capabilities.map((c) => c.toLowerCase());
    if (caps.includes("thinking") || caps.includes("reasoning")) {
      return true;
    }
  }

  if (
    typeof model.props?.chat_template === "string" &&
    model.props.chat_template.length > 0
  ) {
    return REASONING_TEMPLATE_RE.test(model.props.chat_template);
  }

  const displayName = formatModelName(model.entry.id);
  if (
    NON_THINKING_VARIANT_RE.test(displayName) &&
    !/thinking|reasoner|deepseek-r1|r1-distill|qwq/i.test(displayName)
  ) {
    return false;
  }
  return REASONING_NAME_RE.test(displayName);
}

const ZERO_USD = 0 as Model.Cost["input"];

export function mapModelToOpenCode(
  model: DiscoveredLlamaModel,
  providerId: string,
): Model.Info {
  const flags = parseArgsFlags(model.entry.status?.args);

  const contextLimit =
    parsePositiveNumber(model.props?.default_generation_settings?.n_ctx) ??
    flags.ctxSize ??
    parsePositiveNumber(model.entry.meta?.n_ctx) ??
    parsePositiveNumber(model.entry.meta?.n_ctx_train) ??
    DEFAULT_CONTEXT_LIMIT;

  const explicitPredict =
    parsePositiveNumber(model.props?.default_generation_settings?.n_predict) ??
    (flags.nPredict !== undefined && flags.nPredict > 0
      ? flags.nPredict
      : undefined);

  const outputLimit =
    explicitPredict !== undefined
      ? Math.min(explicitPredict, contextLimit)
      : Math.min(contextLimit, MAX_DEFAULT_OUTPUT_LIMIT);

  const inputModalities: string[] = ["text"];

  const caps = new Set((model.capabilities ?? []).map((c) => c.toLowerCase()));
  const hasVision =
    model.props?.modalities?.vision === true ||
    flags.hasMmproj ||
    caps.has("multimodal") ||
    caps.has("vision");
  const hasAudio =
    model.props?.modalities?.audio === true || caps.has("audio");

  if (hasVision) inputModalities.push("image");
  if (hasAudio) inputModalities.push("audio");

  const reasoning = detectReasoning(model, flags);
  const released =
    typeof model.entry.created === "number" && Number.isFinite(model.entry.created)
      ? model.entry.created * 1000
      : 0;

  return {
    id: model.entry.id as Model.ID,
    modelID: model.entry.id as Model.ID,
    providerID: providerId as Provider.ID,
    type: "chat",
    name: formatModelName(model.entry.id),
    ...(reasoning
      ? { compatibility: { reasoningField: "reasoning_content" } }
      : {}),
    capabilities: {
      tools: true,
      input: inputModalities,
      output: ["text"],
      temperature: true,
    },
    variants: [],
    time: { released },
    cost: [
      {
        input: ZERO_USD,
        output: ZERO_USD,
        cache: {
          read: ZERO_USD,
          write: ZERO_USD,
        },
      },
    ],
    status: "active",
    enabled: true,
    limit: {
      context: contextLimit,
      output: outputLimit,
    },
  };
}

export function mergeModelInfo(
  discovered: Model.Info,
  override?: Model.Info,
): Model.Info {
  if (!override) return discovered;

  return {
    ...discovered,
    ...override,
    capabilities: {
      ...discovered.capabilities,
      ...override.capabilities,
      input: override.capabilities?.input ?? discovered.capabilities.input,
      output: override.capabilities?.output ?? discovered.capabilities.output,
    },
    limit: {
      ...discovered.limit,
      ...override.limit,
    },
    compatibility:
      discovered.compatibility || override.compatibility
        ? {
            ...(discovered.compatibility ?? {}),
            ...(override.compatibility ?? {}),
          }
        : undefined,
    settings:
      discovered.settings || override.settings
        ? {
            ...(discovered.settings ?? {}),
            ...(override.settings ?? {}),
          }
        : undefined,
    headers:
      discovered.headers || override.headers
        ? {
            ...(discovered.headers ?? {}),
            ...(override.headers ?? {}),
          }
        : undefined,
    body:
      discovered.body || override.body
        ? {
            ...(discovered.body ?? {}),
            ...(override.body ?? {}),
          }
        : undefined,
    cost: override.cost.length > 0 ? override.cost : discovered.cost,
    variants:
      override.variants.length > 0 ? override.variants : discovered.variants,
  };
}
