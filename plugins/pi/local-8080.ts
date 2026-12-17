// local-8080.ts: Pi extension that sets up the "local" provider from a running Infer Hub
// (or any llama.cpp-compatible server) on port 8080.
//
// Install: copy to ~/.pi/agent/extensions/local-8080.ts (all projects)
//          or to .pi/extensions/local-8080.ts (one project)
//
// At start the extension reads the loaded model, its context window, reasoning support and
// image input from the server. Restart Pi after switching the model in Infer Hub.

import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

export default async function (pi: ExtensionAPI) {
  const host = "http://127.0.0.1:8080";
  const endpoint = `${host}/v1`;

  try {
    const [modelsRes, propsRes] = await Promise.all([
      fetch(`${endpoint}/models`),
      fetch(`${host}/props`).catch(() => null),
    ]);

    if (!modelsRes.ok) return;

    const json = await modelsRes.json();
    const item = json.data?.[0] ?? json.models?.[0];
    if (!item) return;

    const props = propsRes && propsRes.ok ? await propsRes.json() : null;

    // 1. Context window (meta.n_ctx from /models first, then n_ctx from /props)
    const ctx =
      item.meta?.n_ctx ??
      props?.default_generation_settings?.n_ctx ??
      item.meta?.n_ctx_train ??
      32768;

    // 2. Thinking support from chat_template_caps (/props)
    const caps = props?.chat_template_caps ?? {};
    const supportsReasoning = Boolean(
      caps.supports_reasoning_effort || caps.supports_preserve_reasoning
    );

    // 3. Image input from /models or /props
    const modalities = item.architecture?.input_modalities;
    const inputTypes: ("text" | "image")[] = Array.isArray(modalities)
      ? modalities.filter((m: string): m is "text" | "image" => m === "text" || m === "image")
      : props?.modalities?.vision
        ? ["text", "image"]
        : ["text"];

    pi.registerProvider("local", {
      baseUrl: endpoint,
      apiKey: "none",
      api: "openai-completions",
      models: [
        {
          id: item.id,
          name: item.id,
          reasoning: supportsReasoning,
          input: inputTypes.length > 0 ? inputTypes : ["text"],
          cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
          contextWindow: ctx,
          maxTokens: Math.min(16384, Math.floor(ctx / 4)),
        },
      ],
    });
  } catch {
    // No server answers on port 8080
  }
}
