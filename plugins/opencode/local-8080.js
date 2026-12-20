// local-8080.js: OpenCode plugin (v2 plugin API) that sets up the "local" provider from a running
// Infer Hub (or any llama.cpp-compatible server).
//
// Install: copy to ~/.config/opencode/plugins/local-8080.js (all projects)
//          or to .opencode/plugins/local-8080.js (one project)
//
// The plugin asks the server for its models and their real context size (per slot, so
// llama.cpp's --parallel is taken into account) and registers the provider "local".
// Every `interval` seconds it checks again, so switching the model or the context size in
// Infer Hub shows up without restarting OpenCode.
// Ports are tried in order; the first one that answers with a loaded model wins.
// When no server runs, the provider simply does not appear.
//
// Settings (optional), as environment variables or in opencode.json:
//   "plugins": [{ "package": "~/.config/opencode/plugins/local-8080.js",
//                 "options": { "port": [8080], "ctx": 32768 } }]
//
//   host     / LLAMA_HOST      (127.0.0.1)
//   port     / LLAMA_PORT      ports tried in order (default 8080, the Infer Hub proxy)
//                              e.g. LLAMA_PORT=8080,8081 or "port": [8080, 8081]
//   apiKey   / LLAMA_API_KEY   key, if the server was started with --api-key
//   ctx      / LLAMA_CTX       force the context length
//   output   / LLAMA_OUTPUT    response token limit (default ctx/4, at most 32768)
//   interval / LLAMA_INTERVAL  refresh every N seconds (default 30, 0 = off)

const PROVIDER_ID = "local"
const FALLBACK_CTX = 8192
// Reasoning levels for a server that reports supports_reasoning_effort but lists no levels (Basalt); these are Qwen4's
const EFFORTS = ["none", "low", "high", "xhigh"]

function settings(options = {}) {
  const env = process.env
  const pick = (key, envKey, def) => options[key] ?? env[envKey] ?? def
  const host = pick("host", "LLAMA_HOST", "127.0.0.1")
  const raw = pick("port", "LLAMA_PORT", [8080])
  const ports = (Array.isArray(raw) ? raw : String(raw).split(","))
    .map((p) => String(p).trim())
    .filter(Boolean)
  return {
    bases: ports.map((port) => `http://${host}:${port}`),
    apiKey: pick("apiKey", "LLAMA_API_KEY", undefined),
    ctx: Number(pick("ctx", "LLAMA_CTX", 0)) || undefined,
    output: Number(pick("output", "LLAMA_OUTPUT", 0)) || undefined,
    interval: Number(pick("interval", "LLAMA_INTERVAL", 30)),
  }
}

async function getJSON(cfg, base, path, timeoutMs = 3000) {
  const headers = cfg.apiKey ? { Authorization: `Bearer ${cfg.apiKey}` } : {}
  const res = await fetch(base + path, { headers, signal: AbortSignal.timeout(timeoutMs) })
  if (!res.ok) throw Object.assign(new Error(`${path}: HTTP ${res.status}`), { status: res.status })
  return res.json()
}

// llama.cpp lists the template's levels in reasoning_effort_levels; "none" turns thinking off even when not listed
function effortsFromProps(p) {
  const caps = p?.chat_template_caps
  if (caps?.supports_reasoning_effort !== true) return []
  const levels = caps.reasoning_effort_levels
  return Array.isArray(levels) ? [...new Set(["none", ...levels])] : EFFORTS
}

const ctxFromProps = (p) => p?.default_generation_settings?.n_ctx ?? p?.n_ctx

async function discover(cfg, base) {
  const list = await getJSON(cfg, base, "/v1/models") // 503 while a model loads -> throws
  const entries = list?.data ?? []
  if (!entries.length) return []

  let globalProps = {}
  try { globalProps = await getJSON(cfg, base, "/props") } catch {}

  const models = []
  for (const m of entries) {
    // router mode: /props?model=<id>; single model: /props
    let props = globalProps
    try { props = await getJSON(cfg, base, `/props?model=${encodeURIComponent(m.id)}`) } catch {}

    const ctx = cfg.ctx ?? (ctxFromProps(props) > 0 ? ctxFromProps(props) : undefined)
      ?? (m.meta?.n_ctx_train > 0 ? m.meta.n_ctx_train : undefined)
      ?? FALLBACK_CTX
    const output = cfg.output ?? Math.min(Math.floor(ctx / 4), 32768)
    const vision = props?.modalities?.vision === true
    const efforts = effortsFromProps(props)
    const name = m.id.split(/[\\/]/).pop().replace(/\.gguf$/i, "")

    // Shape of Model.Info from @opencode/schema
    models.push({
      id: m.id,
      modelID: m.id,
      providerID: PROVIDER_ID,
      name,
      capabilities: { tools: true, input: vision ? ["text", "image"] : ["text"], output: ["text"] },
      variants: efforts.map((id) => ({ id, settings: { reasoningEffort: id } })),
      time: { released: 0 },
      cost: [],
      status: "active",
      enabled: true,
      limit: { context: ctx, output },
    })
  }
  return models
}

// Tries the ports in order; returns the first server that has a model loaded
async function discoverAny(cfg) {
  for (const base of cfg.bases) {
    try {
      const models = await discover(cfg, base)
      if (models.length) return { base, models }
    } catch {}
  }
  throw new Error("no server answers")
}

export default {
  id: "local-8080",
  async setup(ctx) {
    const cfg = settings(ctx.options)
    let models = []
    let base = cfg.bases[0]
    let fingerprint = ""

    // Transforms are synchronous: they read the current state, the fetching happens beside them.
    const providerReg = await ctx.provider.transform((editor) => {
      if (!models.length) return
      editor.add({
        info: {
          id: PROVIDER_ID,
          name: "local",
          activation: "enabled",
          package: "@opencode/ai/providers/openai-compatible",
          settings: { baseURL: `${base}/v1`, apiKey: cfg.apiKey ?? "sk-no-key" },
        },
        models,
      })
    })

    // When the user has no default model set, use the server's first model
    const modelReg = await ctx.model.transform((editor) => {
      if (models.length && !editor.default.get()) editor.default.set(PROVIDER_ID, models[0].id)
    })

    const refresh = async () => {
      let found
      try { found = await discoverAny(cfg) } catch { found = { base, models } }
      const fp = JSON.stringify([found.base, found.models.map((m) => [m.id, m.limit, m.capabilities.input, m.variants])])
      if (fp === fingerprint) return
      fingerprint = fp
      base = found.base
      models = found.models
      await ctx.provider.reload()
      await ctx.model.reload()
    }

    // First discovery in the background, so OpenCode starts without waiting for it
    refresh().catch(() => {})
    const timer = cfg.interval > 0 ? setInterval(() => refresh().catch(() => {}), cfg.interval * 1000) : undefined
    timer?.unref?.()

    return async () => {
      if (timer) clearInterval(timer)
      await providerReg.dispose()
      await modelReg.dispose()
    }
  },
}
