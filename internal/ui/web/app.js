"use strict"
// infer-hub web UI. Plain DOM, no framework. All server text goes through textContent.

const $ = (id) => document.getElementById(id)
const el = (tag, props = {}, ...children) => {
  const e = document.createElement(tag)
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") e.className = v
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v)
    else if (k in e) e[k] = v
    else e.setAttribute(k, v)
  }
  for (const c of children) if (c != null) e.append(c)
  return e
}

const SVG = "http://www.w3.org/2000/svg"
// icon("play") -> <svg class="i"><use href="#i-play"/></svg>
function icon(name) {
  const s = document.createElementNS(SVG, "svg")
  s.setAttribute("class", "i")
  const u = document.createElementNS(SVG, "use")
  u.setAttribute("href", `#i-${name}`)
  s.append(u)
  return s
}
// store(key) reads, store(key, value) writes localStorage; never throws.
function store(key, value) {
  try {
    if (value === undefined) return localStorage.getItem(key)
    localStorage.setItem(key, value)
  } catch {}
  return null
}

// ---------- theme ----------
const root = document.documentElement
const isDark = () => (root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches)
function themeIcon() {
  $("btn-theme").querySelector("use").setAttribute("href", isDark() ? "#i-sun" : "#i-moon")
}
function toggleTheme() {
  root.dataset.theme = isDark() ? "light" : "dark"
  store("theme", root.dataset.theme)
  themeIcon()
}
{
  const t = store("theme")
  if (t === "light" || t === "dark") root.dataset.theme = t
}

// ---------- tabs ----------
const TABS = ["profiles", "monitor", "chat"]
function showTab(name) {
  for (const t of TABS) {
    $(`tab-${t}`).classList.toggle("hidden", t !== name)
    $(`tab-btn-${t}`).setAttribute("aria-selected", String(t === name))
  }
  if (name === "monitor" && $("log-follow").checked) $("log").scrollTop = $("log").scrollHeight
  if (name === "chat") {
    const box = $("chat-msgs")
    box.scrollTop = box.scrollHeight
    if (!$("chat-input").disabled) $("chat-input").focus()
  }
}

// ---------- advanced ----------
function setAdvanced(on) {
  $("adv-toggle").checked = on
  $("adv").classList.toggle("hidden", !on)
  store("advanced", on ? "1" : "0")
}

// Fields the editor shows as fixed inputs (option names without --): the VRAM-saving option
// set (SPEC §5.1, Stage 18 / 20). SERVER_KEYS are typed fields from the §3.1 catalog,
// in this order; every other option is a Custom options row.
const { SERVER_KEYS } = ChatLib
const VISION_RESIDENCIES = ["cpu", "overlay", "resident"]
const SPEC_VALUES = ["none", "mtp", "dflash", "dflash2", "dspark", "dspine"]
const BUSY = ["starting", "ready", "stopping"]

const S = {
  status: null,
  profiles: [],
  gpus: [], // /api/gpu, for the Host group's head
  models: [],
  tables: [], // n-gram tables [{file, size, modTime, models}] (§3.3)
  selectedId: null,
  draft: null, // profile being edited
  free: [], // [{k, v}] rows of non-common, non-catalog options
  catalog: { model: null, engine: "ninfer", family: "", entries: [], sampling: {} }, // options of the draft's model and its engine (§3.4)
  dirty: false,
  logLines: [],
  metrics: { requests: [], vram: [], mem: [] }, // history of the current run (/api/metrics + SSE)
  usage: { profiles: {}, run: null }, // token counters (/api/usage + SSE "usage")
  stored: {}, // the draft's options as last rendered: unchanged fields keep these values
  optionError: "", // an option set twice in the editor
  rowsLeft: [], // Custom options rows the draft's options do not hold (mergeRows)
  priceError: "", // invalid price field text in the editor
  settingsOpen: false,
  live: ChatLib.liveDecode(), // streamed requests for the Decode speed tile (SSE "decode-live")
  liveShown: false, // the tile shows a live value: the 1 s timer re-renders until it expires
  reqSeen: 0, // request samples received (grows on each server "done" line; releases the held decode value)
}

async function api(method, path, body) {
  const r = await fetch(path, {
    method,
    headers: body === undefined ? {} : { "content-type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  })
  const data = await r.json().catch(() => ({}))
  if (!r.ok) {
    const msg = (data.error || `HTTP ${r.status}`) + (data.problems ? "\n" + data.problems.join("\n") : "")
    throw Object.assign(new Error(msg), { status: r.status, data })
  }
  return data
}

// ---------- banners ----------
function banner(kind, text, { key, actions = [], sticky = false } = {}) {
  const host = $("banners")
  if (key) clearBanner(key)
  const b = el("div", { class: `banner ${kind}` }, el("span", { class: "banner-msg", textContent: text }))
  if (key) b.dataset.key = key
  for (const a of actions) b.append(el("button", { class: "btn sm", textContent: a.label, onclick: a.onclick }))
  b.append(el("button", { class: "btn icon sm banner-close", title: "Dismiss", onclick: () => b.remove() }, icon("x")))
  host.append(b)
  if (!sticky && kind === "info") setTimeout(() => b.remove(), 8000)
}
const clearBanner = (key) => $("banners").querySelectorAll(`[data-key="${CSS.escape(key)}"]`).forEach((n) => n.remove())

const fmt = (n) => (n == null ? "–" : Number(n).toLocaleString("en-US"))
const gib = (bytes) => `${(bytes / 1024 ** 3).toFixed(2)} GiB`

// ---------- status ----------
const setupReady = () => !!(S.status && S.status.setup.ready)
const serverBusy = () => !!(S.status && BUSY.includes(S.status.server.state))

function renderStatus() {
  const st = S.status
  if (!st) return
  const s = st.server
  $("version").textContent = st.version ? `v${st.version}` : ""
  $("state").dataset.s = s.state
  $("state-pill").textContent = s.state.charAt(0).toUpperCase() + s.state.slice(1)
  let detail = ""
  if (s.run && s.state !== "stopped") {
    detail = `${profileName(s.run.profileId)} · ${fmt(s.run.context)} ctx`
    if (s.run.stepDowns && s.run.stepDowns.length) detail += ` (asked ${fmt(s.run.initialContext)})`
  }
  if (s.state === "failed" && s.lastError) detail = `${s.lastError.kind}: ${s.lastError.message}`.slice(0, 160)
  $("state-detail").textContent = detail
  $("state").title = s.lastError ? s.lastError.message : detail // cut off when narrow
  const off = ChatLib.proxyOff(st)
  $("proxy-url").textContent = off ? "proxy off" : st.proxy.listening ? st.proxy.url : `${st.proxy.url} (not listening)`
  $("copy-url").classList.toggle("hidden", off)
  $("ninfer-version").textContent = engineVersion(st)
  $("ninfer-version").title = engineVersion(st)

  const ready = setupReady()
  const busy = serverBusy()
  const selected = S.profiles.find((p) => p.id === S.selectedId)
  const run = runningId()
  $("run-actions").classList.toggle("hidden", !busy)
  $("btn-stop").disabled = s.state === "stopping"
  $("btn-restart").disabled = !ready || s.state !== "ready" || !!st.tuning
  const other = busy && run !== S.selectedId
  const startBtn = $("btn-start")
  const mine = busy && run === S.selectedId
  startBtn.classList.toggle("danger", mine)
  if (mine) {
    startBtn.disabled = s.state === "stopping"
    startBtn.title = "Stop the server"
    startBtn.replaceChildren(icon("stop"), "Stop")
  } else {
    startBtn.disabled = !canStart(selected)
    startBtn.title = exeMissing(selected) || (other ? "Stop the running profile and start this one" : "")
    startBtn.replaceChildren(icon("play"), "Start")
  }
  if (st.tuning && (s.state === "stopped" || s.state === "failed")) $("state-detail").textContent = "parameter assistant running…"
  $("tab-live").classList.toggle("hidden", !busy)
  const r = s.run || {}
  const fails = Math.max(r.toolMarkup || 0, (st.proxy.stats && st.proxy.stats.toolFailures) || 0)
  $("tab-count").textContent = String(fails)
  $("tab-count").classList.toggle("hidden", !(busy && fails > 0))
  renderTunerControls()

  if (st.proxy.error) banner("error", `Proxy cannot listen on port ${st.proxy.port}: ${st.proxy.error}`, { key: "proxy", sticky: true })
  else clearBanner("proxy")

  if (st.orphan) {
    banner("warn", `Port ${st.settings.serverPort} is held by ${st.orphan.image || "a process"} (PID ${st.orphan.pid}) that this app did not start.`, {
      key: "orphan",
      sticky: true,
      actions: [{ label: "Kill it", onclick: killOrphan }],
    })
  } else clearBanner("orphan")

  renderSetup()
  renderStats()
  renderProfileList()
  renderChatState()
}

const runningId = () => (S.status && S.status.server.run && ["starting", "ready"].includes(S.status.server.state) ? S.status.server.run.profileId : null)
const profileName = (id) => (S.profiles.find((p) => p.id === id) || { name: id }).name
function canStart(p) {
  const st = S.status
  return !!(p && p.modelExists && !exeMissing(p) && setupReady() && st && !st.tuning && !["starting", "stopping"].includes(st.server.state))
}

// Tile background from [class, path data] pairs in a 100 × 40 box stretched over the tile.
function chartSvg(paths) {
  const s = document.createElementNS(SVG, "svg")
  s.setAttribute("class", "bg")
  s.setAttribute("viewBox", "0 0 100 40")
  s.setAttribute("preserveAspectRatio", "none")
  s.setAttribute("aria-hidden", "true")
  for (const [cls, d] of paths) {
    const p = document.createElementNS(SVG, "path")
    p.setAttribute("class", cls)
    p.setAttribute("d", d)
    s.append(p)
  }
  return s
}

// spark(points, max): line with an area below from ChatLib.timeLine / trendLine / rateLine points;
// scale 0..max, without max to the highest point × 1.1 (at least 1). null without points.
function spark(pts, max) {
  if (!pts) return null
  const hi = max || Math.max(1, ...pts.map((p) => p.v * 1.1))
  const xy = pts.map((p) => `${p.x.toFixed(2)} ${(39 - (p.v / hi) * 37).toFixed(2)}`)
  const line = `M${xy.join(" L")}`
  return chartSvg([["area", `${line} L${pts.at(-1).x.toFixed(2)} 40 L${pts[0].x.toFixed(2)} 40 Z`], ["line", line]])
}

// tile(label, value, unit, secondary line(s), {bad, chart, id, title}); sub may be an array of lines
function tile(k, v, unit, sub, { bad = false, chart = null, id, title } = {}) {
  const subs = (Array.isArray(sub) ? sub : [sub]).filter(Boolean)
  return el(
    "div",
    { class: `card tile${bad ? " bad" : ""}`, ...(id ? { id } : {}), ...(title ? { title } : {}) },
    chart,
    el("div", { class: "k", textContent: k }),
    el("div", { class: "v" }, v, unit ? el("small", { textContent: unit }) : null),
    ...subs.map((s) => el("div", { class: "s", textContent: s })),
  )
}

// Engine of the run (Run.engine, else the run's profile).
const runEngine = (r) => r.engine || engineOfItem(r.profileId && S.profiles.find((x) => x.id === r.profileId))

// MoE / dense badge (Stage 39) for a ChatLib.moeLabel text; null for "" (unknown).
function moeBadge(label) {
  if (!label) return null
  return el("span", { class: "badge", textContent: label, title: label === "MoE" ? "Mixture-of-experts model (from the model file)" : "Dense model (from the model file)" })
}

// Head of a Monitor tile group from ChatLib.monitorGroups: name, then the group's details.
function groupHead({ id, title, head: h }) {
  const meta = (...parts) => {
    const m = el("span", { class: "meta" }, ...parts)
    m.title = m.textContent // cut off when narrow
    return m
  }
  const out = [el("h3", { textContent: title })]
  if (id === "engine") {
    if (h.engine) out.push(engineBadge(h.engine))
    if (h.profile) out.push(meta(el("b", { textContent: h.profile }), h.model ? " · " : null, h.model ? el("span", { class: "mono", textContent: h.model }) : null))
    if (h.moe) out.push(moeBadge(h.moe))
    if (h.spec) out.push(el("span", { class: "badge accent", textContent: h.spec, title: "Speculative decoding" }))
    if (h.details) out.push(meta(h.details, h.lastRun ? " · last run " : null, h.lastRun ? el("b", { textContent: h.lastRun }) : null))
    if (h.status) {
      const right = el("span", { class: "right" }, el("span", { class: "dot" }), h.status)
      right.dataset.s = h.state
      out.push(right)
    }
  } else if (id === "host") {
    if (h.details) out.push(meta(h.details))
  } else if (h.off) {
    out.push(meta("proxy off", h.run ? ` · ${h.run}` : ""))
  } else if (h.url) {
    out.push(meta("through the proxy ", el("code", { textContent: h.url }), h.listening ? "" : " (not listening)", h.run ? ` · ${h.run}` : ""))
  }
  return out
}

function renderStats() {
  const st = S.status
  const s = (st && st.server) || {}
  const r = s.run || {}
  const p = (st && st.proxy.stats) || {}
  const m = S.metrics
  const now = Date.now()
  const busy = BUSY.includes(s.state)
  // host RAM without a run's sample: status.host, read at request time (Stage 25.5); the Power
  // tile only when the GPU reports power (Stage 38.5)
  // the GPU of the run (or last run): the `device` it started with (its profile's when the run
  // has no options), as the backend's VRAM poller
  const runGpu = ChatLib.runGpu(S.gpus, r.profileId && S.profiles.find((x) => x.id === r.profileId), r)
  const ht = ChatLib.hostTiles(m, { busy, host: st && st.host, freeMiB: r.freeMiB, gpu: runGpu })
  const groups = ChatLib.monitorGroups(st, { profiles: S.profiles, gpus: S.gpus, now, power: !!ht.power })
  const tiles = [] // every tile; the groups pick theirs by id

  const stepped = r.stepDowns && r.stepDowns.length
  const ctxSub = runEngine(r) === "basalt" ? "KV allocated per request" : runEngine(r) === "llamacpp" && !r.kvTokens && !stepped ? "llama.cpp ctx-size" : [r.kvTokens ? `KV ${fmt(r.kvTokens)} tokens` : "", stepped ? `stepped down from ${fmt(r.initialContext)}` : ""].filter(Boolean).join(" · ")
  tiles.push(tile("Context", r.context ? fmt(r.context) : "–", "", ctxSub, { id: "t-ctx" }))

  const hostLine = (t) => spark(ChatLib.timeLine(t.samples, { value: (x) => x.usedMiB }), t.max)
  tiles.push(tile("VRAM", ht.vram.value, ht.vram.unit, ht.vram.sub, { id: "t-vram", chart: hostLine(ht.vram) }))
  tiles.push(tile("Memory", ht.mem.value, ht.mem.unit, ht.mem.sub, { id: "t-mem", bad: ht.mem.bad, chart: hostLine(ht.mem) }))
  if (ht.power) {
    const pw = ht.power
    tiles.push(tile("Power", pw.value, pw.unit, pw.sub, { id: "t-power", chart: spark(ChatLib.timeLine(pw.samples, { value: (x) => x.powerW }), pw.max) }))
  }

  // request charts: up to now, without a server up to the last request
  const lastReq = m.requests.at(-1)
  const lastAt = lastReq ? Date.parse(lastReq.at) : now
  const end = busy ? Math.max(now, lastAt) : lastAt
  const trend = (metric, max) => spark(ChatLib.trendLine(m.requests, { end, parts: ChatLib.REQUEST_PARTS[metric] }), max)

  const tok = m.requests.filter((x) => x.decodeTokS > 0).map((x) => x.decodeTokS)
  const live = S.live.value(now)
  const held = S.live.held(now, S.reqSeen)
  S.liveShown = !!live || held != null
  // the newest sample first: /api/status may lag the metric event by a refresh (no flash, 24.8)
  const dt = ChatLib.decodeTile(live, held ?? (tok.at(-1) || r.lastDecodeTokS))
  tiles.push(tile("Decode speed", dt.value, dt.unit, r.meanDecodeTokS ? `mean ${r.meanDecodeTokS} tok/s` : "", {
    id: "t-tok",
    chart: trend("decode"),
  }))

  const pt = ChatLib.prefillTile(m.requests)
  tiles.push(tile("Prefill", pt.value, pt.unit, pt.sub, { id: "t-prefill", chart: trend("prefill") }))

  const basalt = runEngine(r) === "basalt"
  if (basalt) {
    // Basalt (§3.4): per-request acceptance and expert cache hit from its "done" line
    const acc = m.requests.filter((x) => x.acceptPct != null).map((x) => x.acceptPct)
    const hit = m.requests.filter((x) => x.expertHitPct != null).map((x) => x.expertHitPct)
    const mean = (a) => (a.length ? (a.reduce((x, y) => x + y, 0) / a.length).toFixed(1) : null)
    const lastAcc = r.lastAcceptPct != null ? r.lastAcceptPct : acc.at(-1)
    const lastHit = r.lastExpertHitPct != null ? r.lastExpertHitPct : hit.at(-1)
    tiles.push(tile("Draft acceptance", lastAcc != null ? String(Math.round(lastAcc)) : "–", lastAcc != null ? "%" : "", mean(acc) ? `mean ${mean(acc)} %` : "", {
      id: "t-acc",
      chart: trend("acceptBasalt", 100),
    }))
    tiles.push(tile("Expert cache hit", lastHit != null ? String(Math.round(lastHit * 10) / 10) : "–", lastHit != null ? "%" : "", mean(hit) ? `mean ${mean(hit)} %` : "", {
      id: "t-hit",
      chart: trend("expertHit", 100),
    }))
    tiles.push(tile("RAM warnings", fmt(r.warnings || 0), "", r.lastWarning || "", { id: "t-warn", bad: (r.warnings || 0) > 0 }))
  } else {
    const acc = m.requests.filter((x) => x.specDrafted > 0).map((x) => (100 * (x.specAccepted || 0)) / x.specDrafted)
    const overall = r.specDrafted ? ((100 * r.specAccepted) / r.specDrafted).toFixed(1) : null
    tiles.push(tile("Draft acceptance", acc.length ? String(Math.round(acc.at(-1))) : "–", acc.length ? "%" : "", overall ? `overall ${overall} %` : "", {
      id: "t-acc",
      chart: trend("accept", 100),
    }))
  }

  const lastMin = m.requests.filter((x) => now - Date.parse(x.at) < 60000).length
  tiles.push(tile("Requests", fmt(r.requests || 0), "", m.requests.length ? `${lastMin} / min` : "", { id: "t-req", chart: spark(ChatLib.rateLine(m.requests, { end })) }))

  tiles.push(tile("Tool calls", fmt(r.toolCalls || 0), "", `strict ${fmt(p.strictMarked || 0)} · retries ${fmt(p.strictRetries || 0)}`, { id: "t-tools" }))
  const fails = (r.toolMarkup || 0) + (p.toolFailures || 0)
  tiles.push(tile("Failed tool calls", fmt(fails), "", `server ${fmt(r.toolMarkup || 0)} · proxy ${fmt(p.toolFailures || 0)}`, { id: "t-fails", bad: fails > 0 }))
  tiles.push(tile("Upstream errors", fmt(p.upstreamErrors || 0), "", "proxy → server", { id: "t-upstream", bad: p.upstreamErrors > 0 }))

  // tokens of this run (in / out); the profile's totals and cost estimate below
  const ru = S.usage.run
  const tot = ru && S.usage.profiles[ru.profileId]
  const ct = ChatLib.compactTokens
  const totSub = tot ? `total ${ct(tot.promptTokens)} / ${ct(tot.outputTokens)}${tot.cost != null ? ` · ${ChatLib.approxCost(tot.cost)}` : ""}` : ""
  // the profile's GPU energy (Stage 38.5), kept in usage.json like its tokens: only when it has it
  tiles.push(tile("Tokens", ru && ru.requests ? `${ct(ru.promptTokens)} / ${ct(ru.outputTokens)}` : "–", ru && ru.requests ? "in / out" : "", [totSub, ChatLib.energyLine(tot)], {
    id: "t-tokens",
  }))

  $("stats").classList.toggle("power", !!ht.power)
  const byId = new Map(tiles.map((t) => [t.id, t]))
  for (const g of groups) {
    const box = $(`g-${g.id}`)
    const off = g.id === "engine" && !busy // no server: the last run's figures are not current
    box.classList.toggle("stopped", off)
    const [head, body] = box.children
    head.classList.toggle("bad", !!g.head.bad)
    head.replaceChildren(...groupHead(g))
    body.replaceChildren(...g.tiles.map((id) => (off ? tile(byId.get(id).querySelector(".k").textContent, "–", "", "", { id }) : byId.get(id))))
  }
}
let statsTimer = null
const renderStatsSoon = () => {
  if (statsTimer) return
  statsTimer = setTimeout(() => {
    statsTimer = null
    renderStats()
  }, 200)
}

// ---------- metrics (tile charts) ----------
const MAX_REQUEST_SAMPLES = 2000 // = app.MaxRequestSamples
const MAX_VRAM_SAMPLES = 300 // = app.MaxVRAMSamples
const MAX_MEM_SAMPLES = 300 // = app.MaxMemSamples

async function loadMetrics() {
  try {
    const m = await api("GET", "/api/metrics")
    const req = m.requests || []
    const prev = S.metrics.requests.at(-1)
    const next = req.at(-1)
    if (next && !(prev && prev.at === next.at && prev.req === next.req)) S.reqSeen++
    S.metrics = { requests: req, vram: m.vram || [], mem: m.mem || [] }
    renderStatsSoon()
  } catch {}
}

// ---------- token usage (§3.2) ----------
function setUsage(u) {
  S.usage = { profiles: (u && u.profiles) || {}, run: (u && u.run) || null }
  renderUsage()
  renderStatsSoon()
}

async function loadUsage() {
  try {
    setUsage(await api("GET", "/api/usage"))
  } catch {}
}

const priceFields = () => [$("f-price-in").value, $("f-price-cached").value, $("f-price-out").value]

// Usage box in the editor: the selected profile's counters; the cost uses the prices in the
// form, so unsaved prices show their estimate at once.
function renderUsage() {
  const d = S.draft
  if (!d) return
  const c = S.usage.profiles[d.id] || {}
  $("usage-req").textContent = ChatLib.fmtCount(c.requests)
  $("usage-in").textContent = ChatLib.fmtCount(c.promptTokens)
  $("usage-cached").textContent = c.cachedTokens ? `${ChatLib.fmtCount(c.cachedTokens)} cached` : ""
  $("usage-out").textContent = ChatLib.fmtCount(c.outputTokens)
  const en = ChatLib.energyLine(c) // GPU energy (Stage 38.5), only when the profile has it
  $("usage-energy-box").hidden = !en
  $("usage-energy").textContent = c.energyWh != null ? ChatLib.fmtEnergy(c.energyWh) : ""
  $("usage-energy-req").textContent = c.energyWh != null ? `${ChatLib.fmtEnergy(c.requestEnergyWh)} on requests` : ""
  $("usage-since").textContent = c.since ? `since ${new Date(c.since).toLocaleString()}` : "no requests counted yet"
  $("btn-usage-reset").disabled = !c.requests && c.energyWh == null
  const pr = ChatLib.pricingFrom(...priceFields())
  const cost = pr.error ? null : ChatLib.usageCost(c, pr.pricing)
  $("usage-cost").textContent = cost == null ? "–" : ChatLib.approxCost(cost)
  $("usage-cost-note").textContent = pr.error ? pr.error : cost == null ? "set prices to estimate cost" : S.dirty ? "at the prices below (unsaved)" : "at provider prices"
  $("usage-cost-note").classList.toggle("bad", !!pr.error)
}

async function resetUsage() {
  const d = S.draft
  if (!d || !confirm(`Reset the token counters of '${d.name}'? This cannot be undone.`)) return
  try {
    setUsage(await api("POST", "/api/usage/reset", { profileId: d.id }))
  } catch (e) {
    banner("error", `Reset counters: ${e.message}`)
  }
}

// SSE "metric": one new sample; skipped when loadMetrics already brought it
function onMetric(d) {
  const add = (arr, x, max) => {
    if (arr.some((y) => y.at === x.at && y.req === x.req)) return
    if (arr === S.metrics.requests) S.reqSeen++
    arr.push(x)
    if (arr.length > max) arr.splice(0, arr.length - max)
  }
  if (d.request) add(S.metrics.requests, d.request, MAX_REQUEST_SAMPLES)
  if (d.vram) add(S.metrics.vram, d.vram, MAX_VRAM_SAMPLES)
  if (d.mem) add(S.metrics.mem, d.mem, MAX_MEM_SAMPLES)
  renderStatsSoon()
}

async function refreshStatus() {
  try {
    const wasReady = setupReady()
    S.status = await api("GET", "/api/status")
    clearBanner("status")
    renderStatus()
    if (!wasReady && setupReady()) await loadAll()
  } catch (e) {
    banner("error", `Status: ${e.message}`, { key: "status" })
  }
}
let statusTimer = null
const refreshStatusSoon = () => {
  clearTimeout(statusTimer)
  statusTimer = setTimeout(refreshStatus, 250)
}

// ---------- settings / first run ----------
function renderSetup() {
  const st = S.status
  const ready = st.setup.ready
  const show = !ready || S.settingsOpen
  const dlg = $("setup-card")
  if (show && !dlg.open) {
    fillSettingsForm()
    $("s-adv").open = false
    dlg.showModal()
    dlg.querySelector(".scroll").scrollTop = 0
  } else if (!show && dlg.open) dlg.close()
  $("setup-intro").classList.toggle("hidden", ready)
  $("setup-title").textContent = ready ? "Settings" : "Setup"
  $("btn-settings-close").classList.toggle("hidden", !ready)
  $("config-dir").textContent = `Stored in ${st.configDir}`
  // while the form is being edited, its own check (POST /api/settings/check) wins
  if (S.formCheck && dlg.open) renderChecks(S.formCheck.setup, S.formCheck.settings)
  else renderChecks(st.setup, st.settings)
  $("models-dir").textContent = st.settings.modelsDir
  $("btn-new").disabled = $("btn-rescan-list").disabled = !ready
}

// The path check lines of the Settings form for a setup result and the settings it checked.
function renderChecks(setup, settings) {
  const check = (id, c, okText) => {
    const n = $(id)
    n.textContent = c.ok ? okText : c.error || ""
    n.className = `check-line ${c.ok ? "ok" : "bad"}`
  }
  const todo = (id, text) => {
    $(id).textContent = text
    $(id).className = "check-line hint"
  }
  if (!settings.modelsDir) todo("s-models-check", "Choose the folder with your models")
  else check("s-models-check", setup.modelsDir, `✓ ${setup.modelsDir.models} model file(s)`)
  if (!settings.ninferServe) todo("s-serve-check", "Choose ninfer-serve.exe")
  else check("s-serve-check", setup.ninferServe, `✓ ninfer-serve ${setup.ninferServe.version || ""}`)
  const bc = setup.basalt || {}
  if (!settings.basaltExe) todo("s-basalt-check", "Not set: *.basalt models are listed but cannot start")
  else check("s-basalt-check", bc, `✓ basalt.exe${bc.version ? ` ${bc.version}` : ""} · ${pythonText(bc)}`)
  $("s-basalt-check").title = settings.basaltExe && bc.ok ? ChatLib.pythonRequirementsTitle(bc) : ""
  const lc = setup.llama || {}
  if (!settings.llamaServerExe) todo("s-llama-check", "Not set: *.gguf models are listed but cannot start")
  else check("s-llama-check", lc, `✓ llama-server${lc.version ? ` ${lc.version}` : ""}`)
}

// Which Python a Basalt start uses and where it comes from (§3.5).
function pythonText(c) {
  const v = c.pythonVersion ? `Python ${c.pythonVersion}` : "Python"
  switch (c.pythonSource) {
    case "setting":
      return `${v} from Basalt Python: ${c.python}`
    case "install":
      return `${v} from the install's .venv: ${c.python}`
    case "runner":
      return c.pythonReady
        ? `${v} from the app's environment (${ChatLib.pythonMethod(c.pythonMethod)}): ${c.python}`
        : `Python environment will be made from ${ChatLib.pythonMethod(c.pythonMethod)} at the first start (or with Prepare Python below)`
  }
  return "Python found by Basalt (no requirements.txt or pyproject.toml in the install)"
}

const fmtSize = (b) => (b >= 1 << 30 ? `${(b / (1 << 30)).toFixed(1)} GiB` : `${Math.round(b / (1 << 20))} MiB`)

// The "Basalt Python environments" block of Settings: Prepare, its progress, the list.
async function loadPyEnvs() {
  const box = $("s-pyenv")
  if (!S.status || !S.status.settings.basaltExe) return box.classList.add("hidden")
  let st
  try {
    st = await api("GET", "/api/basalt/python")
  } catch (e) {
    return banner("error", `Basalt Python: ${e.message}`, { key: "pyenv" })
  }
  box.classList.remove("hidden")
  // the stored setup check is from the last settings change; this answer is current
  const bc = S.status.setup.basalt || {}
  if (!S.formCheck && bc.ok) {
    const live = { ...bc, python: st.path, pythonSource: st.source, pythonReady: st.ready, pythonVersion: st.version, pythonMethod: st.method, pythonRequirements: st.requirements }
    $("s-basalt-check").textContent = `✓ basalt.exe${bc.version ? ` ${bc.version}` : ""} · ${pythonText(live)}`
    $("s-basalt-check").title = ChatLib.pythonRequirementsTitle(live)
  }
  const p = st.prepare
  const running = !!(p && p.running)
  $("btn-py-prepare").disabled = running || st.source !== "runner" || st.ready || serverBusy()
  $("btn-py-prepare").title = st.source !== "runner" ? "Basalt Python is set or the install has its own .venv" : st.ready ? "Already made" : ""
  $("s-pyenv-state").textContent = running
    ? "preparing…"
    : p && p.error
      ? `failed: ${p.error}`
      : st.error || (st.source === "runner" ? (st.ready ? `ready (Python ${st.version || "?"})` : "not made yet") : "not used by this install")
  const log = $("s-pyenv-log")
  log.classList.toggle("hidden", !p || (!running && !p.error))
  if (p) {
    log.textContent = p.lines.slice(-40).join("\n")
    log.scrollTop = log.scrollHeight
  }
  const rows = st.envs.map((e) =>
    el(
      "div",
      { class: "row pyenv" },
      el("span", { class: "mono", textContent: e.hash }),
      el("span", { class: "hint", textContent: `${fmtSize(e.bytes)}${e.marker ? ` · Python ${e.marker.python_version} · ${ChatLib.pythonMethod(e.marker.method)}` : ""}${e.pending ? " · unfinished" : e.ready ? "" : " · broken"}` }),
      e.inUse && !e.pending ? el("span", { class: "badge", textContent: "in use" }) : null,
      el("button", {
        class: "btn ghost icon sm",
        type: "button",
        title: e.inUse && !e.pending ? "Used by the current Basalt install" : "Delete this environment",
        disabled: (e.inUse && !e.pending) || running || serverBusy(),
        onclick: () => deletePyEnv(e.hash),
      }, icon("x")),
    ),
  )
  $("s-pyenv-list").replaceChildren(...(rows.length ? rows : [el("span", { class: "hint", textContent: "No environments yet." })]))
}

async function preparePython() {
  try {
    await api("POST", "/api/basalt/python/prepare", {})
  } catch (e) {
    banner("error", `Prepare Python: ${e.message}`, { key: "pyenv" })
  }
  loadPyEnvs()
}

async function deletePyEnv(hash) {
  if (!confirm(`Delete the Python environment ${hash}? It is made again when an install needs it.`)) return
  try {
    await api("DELETE", `/api/basalt/python/envs/${encodeURIComponent(hash)}`)
  } catch (e) {
    banner("error", `Delete environment: ${e.message}`, { key: "pyenv" })
  }
  loadPyEnvs()
}

// The header's engine version: that of the running profile's engine (ninfer-serve, Basalt, llama.cpp).
const engineVersion = (st) => ChatLib.engineVersion(st, st.server.run && runEngine(st.server.run))

const settingsPaths = () => ({
  ninferServe: $("s-serve").value.trim(),
  modelsDir: $("s-models").value.trim(),
  basaltExe: $("s-basalt").value.trim(),
  basaltPython: $("s-basalt-python").value.trim(),
  llamaServerExe: $("s-llama").value.trim(),
})

// Checks the form's paths while typing (debounced; a stale answer is dropped).
let formCheckTimer = null
let formCheckSeq = 0
function checkSettingsSoon() {
  clearTimeout(formCheckTimer)
  formCheckTimer = setTimeout(async () => {
    const seq = ++formCheckSeq
    try {
      const r = await api("POST", "/api/settings/check", settingsPaths())
      if (seq !== formCheckSeq || !$("setup-card").open) return
      S.formCheck = r
      renderChecks(r.setup, r.settings)
    } catch (e) {
      if (seq === formCheckSeq) banner("error", `Settings check: ${e.message}`, { key: "settings-check" })
    }
  }, 400)
}

// Python is only used by Basalt: its section follows the basalt.exe field.
const showPythonSection = () => $("s-python").classList.toggle("hidden", !$("s-basalt").value.trim())

// An error of the Settings form, next to Save (banners are behind the dialog).
function settingsError(text) {
  $("s-error").textContent = text
  $("s-error").classList.toggle("hidden", !text)
}

// Browse…: the app shows the native dialog; the chosen path only fills the field.
async function browsePath(btn) {
  const input = btn.parentElement.querySelector("input")
  const buttons = document.querySelectorAll("#setup-card [data-pick]")
  settingsError("")
  for (const b of buttons) b.disabled = true
  try {
    const r = await api("POST", "/api/pick", { kind: btn.dataset.pick, start: input.value })
    if (r.path && $("setup-card").open) {
      input.value = r.path
      showPythonSection()
      checkSettingsSoon()
    }
  } catch (e) {
    settingsError(`Browse: ${e.message}`)
  } finally {
    for (const b of buttons) b.disabled = false
  }
}

const ADV_FIELDS = { proxyPort: "s-proxy-port", serverPort: "s-server-port", uiPort: "s-ui-port", startupTimeoutSec: "s-timeout", failuresKeep: "s-keep" }

function fillSettingsForm() {
  S.formCheck = null
  settingsError("")
  formCheckSeq++
  const s = S.status.settings
  $("s-serve").value = s.ninferServe
  $("s-models").value = s.modelsDir
  $("s-basalt").value = s.basaltExe || ""
  $("s-basalt-python").value = s.basaltPython || ""
  $("s-llama").value = s.llamaServerExe || ""
  $("s-proxy-port").value = s.proxyPort
  $("s-server-port").value = s.serverPort
  $("s-ui-port").value = s.uiPort
  $("s-timeout").value = s.startupTimeoutSec
  $("s-keep").value = s.failuresKeep
  $("s-autostart").checked = s.autostartProxy
  $("s-open-ui").checked = s.openUIOnStart !== false
  loadStartup()
  showPythonSection()
  loadPyEnvs()
}

// loadStartup fills "Start with Windows" from GET /api/settings (the Run value is not in status).
// Until that answer (or a click) the state is unknown and Save leaves the Run value alone; an
// answer older than the last load or click is dropped (ChatLib.startupField).
const startupField = ChatLib.startupField()
async function loadStartup() {
  const seq = startupField.begin()
  $("s-start-windows-hint").classList.add("hidden")
  try {
    const r = await api("GET", "/api/settings")
    if (!startupField.loaded(seq)) return
    $("s-start-windows").checked = !!r.startWithWindows
    const hint = ChatLib.startWithWindowsHint(r)
    $("s-start-windows-hint").textContent = hint
    $("s-start-windows-hint").classList.toggle("hidden", !hint)
  } catch (e) { /* unknown: Save does not send startWithWindows */ }
}

async function saveSettings() {
  const adv = Object.fromEntries(Object.entries(ADV_FIELDS).map(([k, id]) => [k, $(id).value]))
  const bad = ChatLib.invalidSettings(adv)
  if (bad.length) {
    $("s-adv").open = true
    $(ADV_FIELDS[bad[0].key]).focus()
    return settingsError(bad.map((b) => b.message).join("\n"))
  }
  settingsError("")
  const patch = { ...settingsPaths(), autostartProxy: $("s-autostart").checked,
    openUIOnStart: $("s-open-ui").checked, ...startupField.patch($("s-start-windows").checked) }
  for (const k in adv) patch[k] = Number(adv[k])
  const btn = $("btn-settings-save")
  btn.disabled = true
  try {
    const r = await api("PUT", "/api/settings", patch)
    banner("info", "Settings saved.") // models it found: the new-models banner (after loadAll)
    if (r.setup.ready) S.settingsOpen = false
    await refreshStatus()
    fillSettingsForm()
    if (setupReady()) await loadAll()
  } catch (e) {
    settingsError(e.message)
  } finally {
    btn.disabled = false
  }
}

// ---------- profiles ----------
const kTokens = (n) => (n % 1024 === 0 ? `${n / 1024}k` : fmt(n))
const modelStem = (f) => (f || "").replace(/\.(ninfer|basalt|gguf)$/i, "").replace(/-ninfer-v\d+$/i, "")

function profileCard(p, running) {
  const o = p.options || {}
  const eng = engineOfItem(p)
  const ctx = o[ChatLib.contextKey(eng)]
  const specText = eng === "basalt"
    ? (o.spec === 0 ? "spec off" : o.drafter ? `spec ${o.drafter}` : o.spec != null ? `spec ${o.spec}` : "spec default")
    : eng === "llamacpp" ? (ChatLib.specLabel(eng, o) ? `spec ${ChatLib.specLabel(eng, o)}` : "spec off")
    : o.spec && o.spec !== "none" ? `spec ${o.spec}` : o.spec === "none" ? "spec off" : "spec default"
  const facts = [
    engineBadge(eng),
    moeBadge(ChatLib.moeLabel(p.moe)),
    ctx ? el("span", { class: "badge", textContent: `${kTokens(Number(ctx))} ctx` }) : null,
    el("span", { class: "badge", textContent: specText }),
    p.measured && p.measured.decodeTokS ? el("span", { class: "badge ok", textContent: `${p.measured.decodeTokS} tok/s` }) : null,
    p.source === "default" ? null : el("span", { class: `badge${p.source === "tuner" ? " accent" : ""}`, textContent: p.source || "user" }),
    p.new ? el("span", { class: "badge warn", textContent: "new" }) : null,
    p.modelExists ? null : el("span", { class: "badge bad", textContent: "model missing" }),
    p.modelExists && exeMissing(p) ? el("span", { class: "badge bad", textContent: `${engineOfItem(p) === "basalt" ? "basalt.exe" : "llama-server.exe"} not set`, title: exeMissing(p) }) : null,
  ]
  const go = running
    ? el("button", { class: "btn sm danger", title: "Stop the server", onclick: (e) => { e.stopPropagation(); stopServer() } }, icon("stop"), "Stop")
    : el("button", { class: "btn sm", title: exeMissing(p) ? exeMissing(p) : serverBusy() ? "Stop the running profile and start this one" : "Start this profile", disabled: !canStart(p), onclick: (e) => { e.stopPropagation(); startProfile(p.id) } }, icon("play"), "Start")
  const card = el(
    "div",
    { class: "card pcard", title: p.modelExists ? p.model : `Model file ${p.model} not found`, onclick: () => selectProfile(p.id) },
    el(
      "div",
      { class: "name" },
      el("button", { class: `fav${p.favorite ? " on" : ""}`, title: p.favorite ? "Favorite (click to remove)" : "Favorite", "aria-label": "Favorite", "aria-pressed": String(!!p.favorite), onclick: (e) => { e.stopPropagation(); toggleFavorite(p) } }, icon("star")),
      el("span", { textContent: p.name }),
      running ? el("span", { class: "running", textContent: S.status.server.state }) : null,
    ),
    el("div", { class: "model", textContent: modelStem(p.model) }),
    el("div", { class: "go" }, go),
    el("div", { class: "facts" }, ...facts),
  )
  if (p.id === S.selectedId) card.classList.add("sel")
  if (!p.modelExists) card.classList.add("unavailable")
  return card
}

// Saves at once through its own endpoint; the editor draft (and its "unsaved" state) is not touched.
async function toggleFavorite(p) {
  try {
    await api("PUT", `/api/profiles/${encodeURIComponent(p.id)}/favorite`, { favorite: !p.favorite })
    await loadProfiles()
  } catch (e) {
    banner("error", `Favorite: ${e.message}`)
  }
}

function renderProfileList() {
  const run = runningId()
  const list = ChatLib.sortProfiles(S.profiles, $("p-filter").value)
  $("profile-list").replaceChildren(...list.map((p) => profileCard(p, p.id === run)))
  if (!list.length) $("profile-list").append(el("div", { class: "empty", textContent: S.profiles.length ? "No profile matches the filter." : "No profiles yet." }))
  $("btn-dup").disabled = $("btn-del").disabled = !S.selectedId
}

async function loadProfiles() {
  // favorites first, profiles whose model file is missing last in each group (§5.1)
  S.profiles = ChatLib.sortProfiles(await api("GET", "/api/profiles"))
  renderProfileList()
  renderStatus()
}

function confirmDiscard() {
  return !S.dirty || confirm("Discard unsaved changes to this profile?")
}

function selectProfile(id, { force = false } = {}) {
  if (!force && id !== S.selectedId && !confirmDiscard()) return
  const p = S.profiles.find((x) => x.id === id)
  if (id !== S.selectedId) $("sampling-card").open = false // collapsed when a profile opens (§5.1)
  S.catalog.model = null // read it again: the model file may have been replaced
  S.selectedId = p ? p.id : null
  S.draft = p ? structuredClone(p) : null
  setDirty(false)
  renderEditor()
  renderProfileList()
  renderStatus()
}

function setDirty(v) {
  S.dirty = v
  $("dirty").classList.toggle("hidden", !v)
}

// ---------- editor ----------
function renderModelSelect(current) {
  const files = S.models.map((m) => m.file)
  const opts = files.map((f) => el("option", { value: f, textContent: ChatLib.engineOf(f) === "basalt" ? `${f} (Basalt)` : ChatLib.engineOf(f) === "llamacpp" ? `${f} (llama.cpp)` : `${f} (ninfer)` }))
  if (current && !files.includes(current)) opts.unshift(el("option", { value: current, textContent: `${current} (not found)` }))
  $("f-model").replaceChildren(...opts)
  $("f-model").value = current || ""
}

// The catalog and the model's sampling values for a model file.
async function fetchCatalog(model) {
  const c = await api("GET", `/api/options/catalog?model=${encodeURIComponent(model || "")}`)
  return { model, engine: c.engine || ChatLib.engineOf(model), family: c.family, entries: c.entries || [], sidecars: c.sidecars || null, sampling: c.sampling || {} }
}

// Loads the catalog of a model file; the last one is kept until a profile opens or the models are
// read again (refreshCatalog), as the file may be replaced under the same name.
async function loadCatalog(model) {
  if (S.catalog.model !== model) S.catalog = await fetchCatalog(model)
}

// Draws the form again from what is typed in it, for another model or a new catalog (next): what
// the options cannot hold (a row set twice, an invalid price) is put back.
async function redrawDraft(next = null) {
  const d = S.draft
  readForm() // against the catalog the fields were filled with
  if (next) {
    // a value the profile stores stays, though it was the old file's (readForm left it out)
    for (const e of samplingEntries()) {
      const f = $(`samp-${e.key}`)
      const v = S.stored[e.key]
      if (f && v != null && f.value.trim() === String(v)) d.options[e.key] = v
    }
    S.catalog = next
  }
  const left = S.rowsLeft
  const prices = S.priceError ? priceFields() : null
  await renderEditor()
  if (S.draft !== d) return
  if (left.length) {
    S.free.push(...left)
    renderFree()
  }
  if (prices) ["f-price-in", "f-price-cached", "f-price-out"].forEach((id, i) => { $(id).value = prices[i] })
}

// Reads the draft's catalog again after a model scan: the file may have been replaced under the same
// name. When it changed, fields the user did not change get the new values; unsaved changes stay.
async function refreshCatalog() {
  const model = S.catalog.model
  if (!S.draft || !model) return
  let c
  try {
    c = await fetchCatalog(model)
  } catch (e) {
    return banner("error", `Options catalog: ${e.message}`, { key: "catalog" })
  }
  if (!S.draft || S.catalog.model !== model || JSON.stringify(c) === JSON.stringify(S.catalog)) return
  if (S.dirty) return redrawDraft(c)
  S.catalog = c
  const p = S.profiles.find((x) => x.id === S.selectedId)
  if (p) S.draft = structuredClone(p) // as stored: the preview's readForm drops values equal to the old file's
  return renderEditor()
}

// Engine of the draft's model (from the catalog), and of a profile / model row (API field, or
// the model file's extension).
const draftEngine = () => S.catalog.engine || "ninfer"
const isBasalt = () => draftEngine() === "basalt"
const engineOfItem = (x) => (x && x.engine) || ChatLib.engineOf(x && (x.model || x.file))
const isLlama = () => draftEngine() === "llamacpp"
const ENGINE_TITLES = { basalt: "Runs on Basalt (basalt.exe)", llamacpp: "Runs on llama.cpp (llama-server.exe)", ninfer: "Runs on ninfer (ninfer-serve.exe)" }
const engineBadge = (engine) => el("span", { class: `badge engine ${engine}`, textContent: ChatLib.engineLabel(engine), title: ENGINE_TITLES[engine] || ENGINE_TITLES.ninfer })
// A Basalt / llama.cpp profile needs its exe in Settings to start (§3.4, §3.8): the reason, or "".
function exeMissing(p) {
  const s = (S.status && S.status.settings) || {}
  const eng = p ? engineOfItem(p) : ""
  if (eng === "basalt" && !s.basaltExe) return "Set basalt.exe in Settings"
  if (eng === "llamacpp" && !s.llamaServerExe) return "Set llama-server.exe in Settings"
  return ""
}

// Shows the fields of the draft's engine: ninfer-only fields are hidden for Basalt (§3.4).
function renderEngineFields() {
  const b = isBasalt()
  const l = isLlama()
  for (const n of document.querySelectorAll(".ninfer-only")) n.classList.toggle("hidden", b || l)
  for (const n of document.querySelectorAll(".stepdown")) n.classList.toggle("hidden", b)
  $("sd-hint").textContent = l
    ? "If the GPU runs out of memory, start with a smaller context. Only with fit off: fit on places the layers itself."
    : "If the GPU runs out of memory, start with a smaller context."
  $("editor-engine").textContent = ChatLib.engineLabel(draftEngine())
  $("editor-engine").className = `badge engine ${draftEngine()}`
  $("ctx-hint").textContent = b
    ? "Max tokens per request. Basalt allocates the KV cache per request, so a large context costs nothing until used."
    : l ? "Context size (--ctx-size), shared by the parallel slots. More context uses more VRAM."
    : "Max tokens per conversation. More context uses more VRAM."
  $("mem-hint").replaceChildren(
    ...(b
      ? ["Empty = Basalt default. ", el("span", { class: "badge", textContent: "entry" }), " options go in the model entry of the launch JSON, ", el("span", { class: "badge", textContent: "engine" }), " options in \"engine\". ", el("span", { class: "badge warn", textContent: "lossy" }), " options change the output. Any other Basalt option: Custom options."]
      : l ? ["Empty = llama-server default. mmproj and model-draft pick a file from the model's folder. ", el("span", { class: "badge warn", textContent: "lossy" }), " options change the output. Any other llama-server option: Custom options (true = --name, false = --no-name)."]
      : ["Empty = ninfer default. ", el("span", { class: "badge warn", textContent: "lossy" }), " options change the output. Other ninfer options: Custom options."]),
  )
  $("free-hint-basalt").classList.toggle("hidden", !b)
  $("misc-title").textContent = b ? "Strict tools, notes" : "Step-down, strict tools, notes"
  $("preview-ini-label").textContent = l ? "Arguments file (.args)" : "Launch file"
}

async function renderEditor() {
  const d = S.draft
  $("editor-card").classList.toggle("hidden", !d)
  if (!d) return
  try {
    await loadCatalog(d.model)
  } catch (e) {
    banner("error", `Options catalog: ${e.message}`, { key: "catalog" })
  }
  if (S.draft !== d) return // another profile was selected meanwhile
  const o = d.options
  S.stored = { ...o }
  $("editor-title").textContent = d.name
  $("editor-source").textContent = d.source === "default" ? "" : d.source || "" // "default" only misleads
  $("editor-source").className = `badge${d.source === "tuner" ? " accent" : ""}`
  $("f-name").value = d.name
  $("f-id").value = d.id
  renderModelSelect(d.model)
  $("f-model-id").value = o["model-id"] ?? ""
  $("f-max-context").value = o[ChatLib.contextKey(engineOfItem(d))] ?? ""
  const spec = $("f-spec")
  spec.replaceChildren(el("option", { value: "", textContent: "server default" }), ...SPEC_VALUES.map((v) => el("option", { value: v, textContent: v })))
  if (o.spec != null && !SPEC_VALUES.includes(String(o.spec))) spec.append(el("option", { value: String(o.spec), textContent: String(o.spec) }))
  spec.value = o.spec ?? ""
  $("f-vision").checked = o.vision === true
  const res = $("f-vision-residency")
  res.replaceChildren(el("option", { value: "", textContent: "server default (cpu)" }), ...VISION_RESIDENCIES.map((v) => el("option", { value: v, textContent: v })))
  if (o["vision-residency"] != null && !VISION_RESIDENCIES.includes(String(o["vision-residency"])))
    res.append(el("option", { value: String(o["vision-residency"]), textContent: `${o["vision-residency"]} (not in the list)` }))
  res.value = o["vision-residency"] ?? ""
  renderEngineFields()
  renderMem(o)
  renderSampling(o)
  S.free = ChatLib.splitOptions(o, ChatLib.fieldKeys(S.catalog.entries.map((e) => e.key), draftEngine())).free
  // ninfer's image switch shows true / false only: another value is a row
  if (!isBasalt() && !isLlama() && o.vision != null && typeof o.vision !== "boolean") S.free.unshift({ k: "vision", v: String(o.vision) })
  renderFree()
  $("f-sd-enabled").checked = d.contextStepDown.enabled
  $("f-sd-step").value = d.contextStepDown.step
  $("f-sd-min").value = d.contextStepDown.min
  $("f-strict").checked = d.strictTools.enabled
  $("f-strict-only").value = (d.strictTools.only || []).join(", ")
  $("f-notes").value = d.notes || ""
  const pr = d.pricing || {}
  $("f-price-in").value = d.pricing ? pr.inPerMTok ?? "" : ""
  $("f-price-cached").value = pr.cachedInPerMTok ?? ""
  $("f-price-out").value = d.pricing ? pr.outPerMTok ?? "" : ""
  S.priceError = ""
  renderUsage()
  const m = d.measured
  $("measured-box").classList.toggle("hidden", !m)
  if (m) {
    const parts = [
      "Measured on ", el("b", { textContent: m.gpu || "GPU" }),
      " · max context ", el("b", { textContent: fmt(m.maxContext) }),
      m.decodeTokS ? " · " : null, m.decodeTokS ? el("b", { textContent: `${m.decodeTokS} tok/s` }) : null,
      m.freeAfterStartMiB != null ? ` · ${fmt(Math.round(m.freeAfterStartMiB))} MiB free` : null,
      m.at ? ` · ${new Date(m.at).toLocaleDateString()}` : null,
      m.vision ? ` · with image input (${m.vision})` : null,
    ]
    $("measured").replaceChildren(...parts.filter((x) => x != null))
  }
  renderBasicControls()
  schedulePreview()
}

// Catalog entries shown in Server options, in SERVER_KEYS order (those the model's family has).
const serverEntries = () => ChatLib.serverKeys(draftEngine()).map((k) => S.catalog.entries.find((e) => e.key === k)).filter(Boolean)

// Catalog entries of the Sampling section (§3.7), in ChatLib's order.
const samplingEntries = () => ChatLib.samplingKeys(draftEngine()).map((k) => S.catalog.entries.find((e) => e.key === k)).filter(Boolean)

// The drafter "On" and the Image input switch pick per model family (ChatLib, SPEC §5.5, §3.1).
const defaultSpec = () => ChatLib.defaultSpec(S.catalog.family)
const defaultVisionResidency = () => ChatLib.defaultVisionResidency(S.catalog.family)

function visionHint() {
  if (S.catalog.family === "inkling2") return "Lets the model read images. Uses a little GPU memory (~0.2 GiB)."
  if (S.catalog.family === "flashnext") return "Lets the model read images. The vision tower stays on the GPU, so it uses some GPU memory."
  return "Lets the model read images. Runs on the CPU, so it uses no GPU memory; slower per image."
}

// Tables (files) that match the draft's model (§3.3).
const matchingTables = () => S.tables.filter((t) => S.draft && (t.models || []).includes(S.draft.model)).map((t) => t.file)

// The form field of an option a catalog requirement names (spec is a basic field).
const optionField = (key) => $(key === "spec" && !isBasalt() ? "f-spec" : `mem-${key}`)

// After a change of the option key: clears the Server options fields that need another value of
// it (expert-host-mib without host experts, draft-tokens without a drafter).
function clearUnmet(key) {
  for (const x of serverEntries()) {
    const f = x.requires && x.requires.key === key && !requirementMet(x) && $(`mem-${x.key}`)
    if (f) f.value = ""
  }
}

function setVision(on) {
  if (on) $("f-vision-residency").value = defaultVisionResidency()
  else {
    $("f-vision-residency").value = ""
    const i = S.free.findIndex((r) => r.k.trim() === "vision-max-merged") // turning images off removes all vision options
    if (i >= 0) {
      S.free.splice(i, 1)
      renderFree()
    }
  }
  changed()
}

// Context chips and the spec On/Off switch mirror the real fields.
function renderBasicControls() {
  const ctx = Number($("f-max-context").value)
  for (const c of $("ctx-chips").children) c.classList.toggle("on", Number(c.dataset.ctx) === ctx)
  const spec = $("f-spec").value
  const on = spec !== "" && spec !== "none"
  for (const b of $("spec-seg").children) b.classList.toggle("on", spec !== "" && (b.dataset.on === "1") === on)
  $("spec-hint").textContent = on
    ? `Faster replies, uses some VRAM (${spec}).`
    : spec === "" ? "Server default. On = faster replies, uses some VRAM." : "Faster replies, uses some VRAM."
  const res = $("f-vision-residency").value
  $("vision-hint").textContent = visionHint() + ($("f-vision").checked && res && res !== defaultVisionResidency() ? ` (${res})` : "")
  // measured with other vision options than the form has now (§5.5, Stage 13.5): a hint only
  const mismatch = ChatLib.visionMismatch({ vision: $("f-vision").checked, "vision-residency": res }, S.draft && S.draft.measured)
  for (const id of ["vision-mismatch", "measured-mismatch"]) {
    $(id).textContent = mismatch
    $(id).classList.toggle("hidden", !mismatch)
  }
  for (const e of serverEntries()) {
    const f = e.requires && $(`mem-${e.key}`)
    if (f) f.disabled = ChatLib.fieldLocked(requirementMet(e), f.value, document.activeElement === f) // e.g. host experts only (§3.1)
  }
  renderSamplingState()
  $("free-count").textContent = S.free.length ? `${S.free.length} option${S.free.length > 1 ? "s" : ""}` : ""
}

function setSpec(on) {
  const sel = $("f-spec")
  if (on) {
    if (sel.value === "" || sel.value === "none") sel.value = defaultSpec()
    const dt = $("mem-draft-tokens")
    const n = String(ChatLib.defaultDraftTokens(S.catalog.family)) // --spec mtp needs draft-tokens
    if (sel.value === "mtp" && dt && dt.value.trim() === "") dt.value = n
    else if (sel.value === "mtp" && !dt && !S.free.some((r) => r.k.trim() === "draft-tokens")) {
      S.free.push({ k: "draft-tokens", v: n })
      renderFree()
    }
  } else sel.value = "none"
  clearUnmet("spec")
  changed()
}

function lossyText(e) {
  if (!e.lossy) return null
  return e.losslessValues && e.losslessValues.length ? `lossy except ${e.losslessValues.join(", ")}` : "lossy"
}

// An entry whose catalog "requires" names another field's value (§3.1): is that value set now?
function requirementMet(e) {
  if (!e.requires) return true
  const f = optionField(e.requires.key)
  return !!f && (e.requires.values.includes(f.value) || (!!e.requires.allowUnset && f.value === ""))
}

// Server options: one typed field per SERVER_KEYS catalog entry; empty = ninfer default.
function renderMem(o) {
  const fam = ChatLib.familyLabel(draftEngine(), S.catalog.family)
  const engName = isBasalt() ? "Basalt" : isLlama() ? "llama.cpp" : ""
  $("mem-family").textContent = fam ? `(${engName ? `${engName}, ` : ""}model family: ${fam})` : engName ? `(${engName})` : "(options for all models)"
  const rows = serverEntries().map((e) => {
    const id = `mem-${e.key}`
    const cur = o[e.key]
    const def = e.default ? `default (${e.default})` : "default"
    let field
    if (isLlama() && (e.key === "mmproj" || e.key === "model-draft")) {
      // the model's folder's vision projectors / drafters (§3.8); choosing a drafter fills spec-type
      field = el("select", { id }, ...ChatLib.sidecarChoices(S.catalog.sidecars, e.key, cur).map((c) => el("option", { value: c.value, textContent: c.label })))
      field.addEventListener("change", () => {
        const st = $("mem-spec-type")
        if (e.key === "model-draft" && st && field.value && st.value === "") st.value = ChatLib.drafterSpecType(field.value, S.catalog.sidecars)
        changed()
      })
    } else if (e.key === "ngram-table") {
      // only the tables that match the model (§3.3); empty = none
      const vals = matchingTables()
      field = el("select", { id }, el("option", { value: "", textContent: "none" }), ...vals.map((v) => el("option", { value: v, textContent: v })))
      if (cur != null && !vals.includes(String(cur))) field.append(el("option", { value: String(cur), textContent: `${cur} (not a matching table)` }))
      field.addEventListener("change", changed)
    } else if (e.type === "enum" || e.type === "bool") {
      const vals = e.type === "bool" ? ["true", "false"] : e.values || []
      field = el("select", { id }, el("option", { value: "", textContent: def }), ...vals.map((v) => el("option", { value: v, textContent: v })))
      if (cur != null && !vals.includes(String(cur))) field.append(el("option", { value: String(cur), textContent: `${cur} (not in the list)` }))
      field.addEventListener("change", () => {
        clearUnmet(e.key) // options that need another value of this one (expert-host-mib without host experts)
        changed()
      })
    } else {
      const range = ChatLib.rangeText(e)
      field = el("input", { id, type: "text", spellcheck: false, inputMode: e.type === "int" ? "numeric" : "decimal", placeholder: range ? `${def}, ${range}` : def })
      field.addEventListener("input", changed)
    }
    field.value = cur == null ? "" : String(cur)
    const lossy = lossyText(e)
    const scope = e.scope ? el("span", { class: "badge", textContent: e.scope, title: e.scope === "entry" ? "model entry option" : "engine option" }) : null
    const name = el("span", { class: "name", title: e.key }, e.key, " ", lossy ? el("span", { class: "badge warn", textContent: lossy }) : null, scope)
    const extra = (e.excludes && e.excludes.length ? ` (not with ${e.excludes.join(", ")})` : "") + (e.requires ? ` (only with ${e.requires.key} = ${e.requires.values.join(" or ")})` : "")
    const desc = el("span", { class: "desc", textContent: e.help + extra, title: e.help })
    field.classList.add("input")
    if (e.requires) field.addEventListener("blur", renderBasicControls) // left empty: lock it now
    const rm = el("button", { class: "btn ghost icon", title: `Clear (use ${engName || "server"} default)`, onclick: () => { field.value = ""; changed() } }, icon("x"))
    return el("div", { class: "opt mem" + (cur == null ? " unset" : "") }, name, field, desc, rm)
  })
  $("mem-options").replaceChildren(...rows)
}

// Sampling defaults (§3.7): fields filled with the model's values; only a different value is stored
// (readForm). Clearing a field or its button brings the model's value back.
function renderSampling(o) {
  const model = S.catalog.sampling
  $("sampling-hint").textContent = "Defaults for requests that do not set them: a value sent by the client wins." +
    (Object.keys(model).length ? " Filled with the model's own values." : " The model file has no values of its own.") +
    (draftEngine() === "ninfer" ? " They apply with and without thinking." : "")
  const rows = samplingEntries().map((e) => {
    const m = model[e.key]
    const reset = () => { field.value = m == null ? "" : String(m) }
    const range = ChatLib.rangeText(e)
    const field = el("input", { id: `samp-${e.key}`, class: "input", type: "text", spellcheck: false, inputMode: "decimal", "aria-label": e.key, placeholder: `default (${e.default})${range ? `, ${range}` : ""}` })
    field.value = o[e.key] == null ? (m == null ? "" : String(m)) : String(o[e.key])
    field.addEventListener("input", changed)
    field.addEventListener("blur", () => {
      if (field.value.trim() !== "") return
      reset()
      renderSamplingState()
    })
    const name = el("span", { class: "name", title: e.key }, e.key, " ", el("span", { class: "badge accent hidden", textContent: "changed" }))
    const desc = el("span", { class: "desc", textContent: e.help, title: e.help })
    const title = m == null ? "Clear (use the engine's default)" : `Back to the model's value (${m})`
    const rm = el("button", { class: "btn ghost icon", title, "aria-label": title, onclick: () => { reset(); changed() } }, icon("x"))
    return el("div", { class: "opt mem", "data-key": e.key }, name, field, desc, rm)
  })
  $("sampling-options").replaceChildren(...rows)
  renderSamplingState()
}

// Marks the changed sampling fields and lists them in the section's header.
function renderSamplingState() {
  const fields = samplingEntries().map((e) => ({ key: e.key, text: ($(`samp-${e.key}`) || {}).value, model: S.catalog.sampling[e.key] }))
  for (const f of fields) {
    const row = $("sampling-options").querySelector(`[data-key="${f.key}"]`)
    if (!row) continue
    const on = ChatLib.samplingChanged(f.text, f.model)
    row.querySelector(".badge").classList.toggle("hidden", !on)
    row.querySelector("button").classList.toggle("invisible", !on)
  }
  $("sampling-sum").textContent = ChatLib.samplingSummary(fields)
}

function renderFree() {
  const rows = S.free.map((row, i) => {
    const k = el("input", { class: "input mono", type: "text", value: row.k, spellcheck: false, placeholder: "option-name" })
    const v = el("input", { class: "input mono", type: "text", value: row.v, spellcheck: false, placeholder: "value" })
    k.oninput = () => {
      row.k = k.value
      changed()
    }
    v.oninput = () => {
      row.v = v.value
      changed()
    }
    const rm = el("button", { class: "btn ghost icon", title: "Remove (use server default)", onclick: () => { S.free.splice(i, 1); renderFree(); changed() } }, icon("x"))
    return el("div", { class: "opt free" }, k, v, rm)
  })
  $("free-options").replaceChildren(...rows)
  renderBasicControls()
}

const typed = ChatLib.typedOption

function readForm() {
  const d = S.draft
  d.name = $("f-name").value.trim() || d.id
  d.model = $("f-model").value
  const o = {}
  const set = (k, raw, conv = typed) => {
    const t = raw.trim()
    if (t !== "") o[k] = ChatLib.keepStored(S.stored[k], t, conv)
  }
  set(ChatLib.contextKey(draftEngine()), $("f-max-context").value, ChatLib.typedNumber)
  if (!isBasalt() && !isLlama()) {
    // ninfer's basic fields; Basalt's spec / vision are Server options fields (§3.4)
    set("model-id", $("f-model-id").value, (t) => t)
    set("spec", $("f-spec").value, (t) => t)
    if ($("f-vision").checked) o.vision = true
    else if (S.stored.vision === false) o.vision = false
    set("vision-residency", $("f-vision-residency").value, (t) => t)
  }
  for (const e of serverEntries()) {
    const f = $(`mem-${e.key}`)
    if (f) set(e.key, f.value, e.type === "enum" || e.type === "path" ? (t) => t : e.type === "int" || e.type === "float" ? ChatLib.typedNumber : typed)
  }
  for (const e of samplingEntries()) {
    const f = $(`samp-${e.key}`)
    if (f && ChatLib.samplingChanged(f.value, S.catalog.sampling[e.key])) set(e.key, f.value, ChatLib.typedNumber)
  }
  const merged = ChatLib.mergeRows(o, S.free, S.stored)
  S.optionError = merged.error
  S.rowsLeft = merged.left
  d.options = merged.options
  d.contextStepDown = { enabled: $("f-sd-enabled").checked, step: Number($("f-sd-step").value), min: Number($("f-sd-min").value) }
  d.strictTools = { enabled: $("f-strict").checked, only: $("f-strict-only").value.split(",").map((s) => s.trim()).filter(Boolean) }
  d.notes = $("f-notes").value
  const pr = ChatLib.pricingFrom(...priceFields())
  S.priceError = pr.error || ""
  if (!pr.error) d.pricing = pr.pricing // an invalid field keeps the last valid pricing; Save is refused
}

function changed() {
  setDirty(true)
  renderBasicControls()
  schedulePreview()
}

let previewTimer = null
function schedulePreview() {
  clearTimeout(previewTimer)
  previewTimer = setTimeout(async () => {
    if (!S.draft) return
    readForm()
    $("editor-title").textContent = S.draft.name
    try {
      const r = await api("POST", "/api/preview", S.draft)
      $("preview-ini").textContent = r.ok ? r.ini : ""
      $("preview-path").textContent = r.ok ? `(${r.iniPath})` : ""
      $("preview-cmd").textContent = r.ok ? r.commandLine : ""
      const errs = [S.priceError, S.optionError, ...(r.errors || [])].filter(Boolean)
      $("preview-errors").replaceChildren(...errs.map((e) => el("li", { textContent: e })))
      // option checks that do not stop a save or start (§3.6)
      $("preview-warnings").replaceChildren(...(r.warnings || []).map((w) => el("li", { textContent: w })))
      $("basic-errors").textContent = ChatLib.firstOf(errs)
      $("basic-warnings").textContent = r.warnings && r.warnings.length ? `Warning: ${ChatLib.firstOf(r.warnings)}` : ""
      $("basic-warnings").title = (r.warnings || []).join("\n")
    } catch (e) {
      $("preview-ini").textContent = $("preview-cmd").textContent = ""
      $("preview-errors").replaceChildren(el("li", { textContent: e.message }))
      $("preview-warnings").replaceChildren()
      $("basic-errors").textContent = e.message
      $("basic-warnings").textContent = ""
    }
  }, 200)
}

async function saveDraft() {
  readForm()
  if (S.priceError || S.optionError) throw new Error(S.priceError || S.optionError)
  const saved = await api("PUT", `/api/profiles/${encodeURIComponent(S.draft.id)}`, S.draft)
  clearBanner("save") // an error banner from an earlier failed save
  setDirty(false)
  await loadProfiles()
  selectProfile(saved.id, { force: true })
  return saved
}

function slug(s) {
  return s.toLowerCase().replace(/[^a-z0-9._-]+/g, "-").replace(/^[-._]+|[-.]+$/g, "").replace(/\.\.+/g, ".").slice(0, 80)
}

async function newProfile(base, model) {
  if (!confirmDiscard()) return
  const name = prompt("Profile name", base ? `${base.name} copy` : model ? model.replace(/^.*[\\/]/, "").replace(/\.(ninfer|basalt|gguf)$/i, "") : "New profile")
  if (!name) return
  let id = slug(name) || "profile"
  for (let n = 2; S.profiles.some((p) => p.id === id); n++) id = `${slug(name) || "profile"}-${n}`
  const p = base
    ? { ...structuredClone(base), id, name, source: "user", measured: null }
    : (() => {
        const m = model || (S.models[0] && S.models[0].file) || ""
        return { id, name, source: "user", model: m, options: ChatLib.newProfileOptions(ChatLib.engineOf(m)) }
      })()
  delete p.modelExists
  delete p.new
  delete p.favorite // a copy is never a favorite (the server drops it too)
  try {
    await api("POST", "/api/profiles", p)
    setDirty(false)
    await loadProfiles()
    selectProfile(id, { force: true })
    loadModels()
  } catch (e) {
    banner("error", `Create profile: ${e.message}`)
  }
}

async function deleteProfile() {
  if (!S.selectedId || !confirm(`Delete profile '${S.selectedId}'?`)) return
  try {
    await api("DELETE", `/api/profiles/${encodeURIComponent(S.selectedId)}`)
    setDirty(false)
    await loadProfiles()
    selectProfile(S.profiles[0] && S.profiles[0].id, { force: true })
    loadModels()
  } catch (e) {
    banner("error", `Delete: ${e.message}`)
  }
}

// ---------- models ----------
async function loadModels() {
  try {
    const r = await api("GET", "/api/models")
    S.models = r.models
    S.tables = r.tables || []
  } catch (e) {
    S.models = []
    S.tables = []
    if (setupReady()) banner("error", `Models: ${e.message}`)
  }
  renderModels()
  await refreshCatalog()
  if (S.draft && !S.dirty) renderEditor() // model select and n-gram table select
}

function renderModels() {
  $("models-empty").classList.toggle("hidden", S.models.length > 0)
  if (!S.models.length) return $("models").replaceChildren()
  const head = el("tr", {}, ...["File", "Engine", "Family", "Size", "Modified", "Profiles", ""].map((h) => el("th", { textContent: h })))
  const rows = S.models.map((m) =>
    el(
      "tr",
      {},
      el("td", { textContent: m.file }),
      el("td", {}, engineBadge(engineOfItem(m))),
      el("td", { textContent: ChatLib.familyLabel(engineOfItem(m), m.family) || m.family || "–", title: m.family || "" }),
      el("td", { class: "num", textContent: gib(m.size) }),
      el("td", { textContent: new Date(m.modTime).toLocaleDateString() }),
      el("td", {}, ...m.profiles.flatMap((id, i) => [i ? ", " : null, el("button", { class: "linklike", textContent: id, onclick: () => selectProfile(id) })])),
      el("td", { class: "row-actions" }, el("button", { class: "btn sm", textContent: "New profile", onclick: () => newProfile(null, m.file) })),
    ),
  )
  $("models").replaceChildren(el("thead", {}, head), el("tbody", {}, ...rows))
}

async function rescan() {
  try {
    const r = await api("POST", "/api/models/rescan", {})
    await loadProfiles()
    S.models = r.models
    S.tables = r.tables || []
    renderModels()
    await refreshCatalog()
    if (S.draft && !S.dirty) renderEditor() // model select and n-gram table select
    // new models: the new-models banner (redrawn from the profiles) says so; a second one would repeat it
    const msg = ChatLib.rescanMessage(r)
    if (msg) banner("info", msg, { key: "rescan" })
    else clearBanner("rescan")
    newModelsBanner()
  } catch (e) {
    banner("error", `Rescan: ${e.message}`)
  }
}

function newModelsBanner() {
  // from the profiles just loaded: S.status is refreshed less often and would lag a save or rescan
  const ids = S.profiles.filter((p) => p.new).map((p) => p.id)
  if (!ids.length) return clearBanner("new-models")
  // the parameter assistant is for ninfer profiles only (Basalt: KV per request, §3.4; llama.cpp: fit, §3.8)
  const tunable = ids.filter((id) => engineOfItem(S.profiles.find((p) => p.id === id)) === "ninfer")
  banner("info", `New model(s) found; default profiles created: ${ids.join(", ")}.${tunable.length ? " Their context is a safe default; the parameter assistant finds what fits." : ""}`, {
    key: "new-models",
    sticky: true,
    actions: tunable.length ? [{ label: "Open assistant", onclick: () => openTuner(tunable[0]) }] : [],
  })
}

// ---------- server ----------
// Starts profile id (a running server is replaced by a restart) and switches to Monitor once the
// request is accepted.
async function startProfile(id) {
  const restart = serverBusy()
  try {
    if (S.dirty && id === S.selectedId) await saveDraft()
    clearBanner("start")
    clearBanner("stepdown")
    S.logLines = []
    renderLog()
    await api("POST", restart ? "/api/server/restart" : "/api/server/start", { profileId: id })
    showTab("monitor")
  } catch (e) {
    banner("error", `${restart ? "Restart" : "Start"}: ${e.message}`, { key: "start", sticky: true })
  }
  refreshStatus()
}

// Header Restart: the running profile again.
async function restartServer() {
  const run = S.status && S.status.server.run
  if (run) await startProfile(run.profileId)
}

async function stopServer() {
  try {
    await api("POST", "/api/server/stop", {})
  } catch (e) {
    banner("error", `Stop: ${e.message}`)
  }
  refreshStatus()
}

async function killOrphan() {
  if (!confirm("Kill the server process tree that holds the server port?")) return
  try {
    const r = await api("POST", "/api/server/kill-orphan", {})
    banner("info", `Killed PID ${r.killed.pid}.`)
    clearBanner("start")
  } catch (e) {
    banner("error", `Kill: ${e.message}`)
  }
  setTimeout(refreshStatus, 500)
}

// After a start that had to lower the context, offer to store the context that fitted.
async function onReady() {
  await refreshStatus()
  clearBanner("stepdown")
  const run = S.status && S.status.server.run
  if (!run || !run.stepDowns || !run.stepDowns.length) return
  banner("warn", `Started with ${fmt(run.context)} tokens instead of ${fmt(run.initialContext)} (not enough GPU memory).`, {
    key: "stepdown",
    sticky: true,
    actions: [{ label: `Store ${fmt(run.context)} in profile`, onclick: () => useContext(run.profileId, run.context) }],
  })
}

async function useContext(id, context) {
  try {
    const p = await api("GET", `/api/profiles/${encodeURIComponent(id)}`)
    p.options[ChatLib.contextKey(engineOfItem(p))] = context
    await api("PUT", `/api/profiles/${encodeURIComponent(id)}`, p)
    await loadProfiles()
    if (S.selectedId === id && !S.dirty) selectProfile(id, { force: true })
    else if (S.selectedId === id) banner("info", "Saved; your unsaved edits in the editor still show the old value.")
    clearBanner("stepdown")
  } catch (e) {
    banner("error", `Store context: ${e.message}`)
  }
}

// ---------- log ----------
// ninfer's levels, Basalt's "warning:" / "error:" / RAM guard lines and its "sN done" lines (§3.4)
const isWarn = (l) => /\b(WARN|ERROR|FATAL)\b|\b(warning|error):|RAM low/.test(l)
const isReq = (l) => /req#\d+ (done|started|tool)|\] s\d+ done\b/.test(l)
function lineClass(line) {
  if (/\b(ERROR|FATAL)\b/.test(line)) return "error"
  if (/\bWARN\b/.test(line)) return "warn"
  if (/req#\d+ done/.test(line)) return "req"
  return ""
}
const logOpen = () => $("log-toggle").getAttribute("aria-expanded") === "true"
function toggleLog() {
  const open = !logOpen()
  $("log-toggle").setAttribute("aria-expanded", String(open))
  $("log-card").classList.toggle("collapsed", !open)
  renderLog()
}
function renderLog() {
  if (!logOpen()) return // rendered when it opens
  const f = $("log-filter").value
  const q = $("log-search").value.trim().toLowerCase()
  const lines = S.logLines.filter((l) => (f === "all" || (f === "warn" && isWarn(l)) || (f === "req" && isReq(l))) && (!q || l.toLowerCase().includes(q)))
  const log = $("log")
  log.replaceChildren(...lines.slice(-1500).map((l) => el("div", { class: lineClass(l), textContent: l })))
  if ($("log-follow").checked) log.scrollTop = log.scrollHeight
}
let logTimer = null
const renderLogSoon = () => {
  if (logTimer) return
  logTimer = setTimeout(() => {
    logTimer = null
    renderLog()
  }, 100)
}

// ---------- events ----------
function onServerEvent(e) {
  const d = e.data || {}
  switch (e.type) {
    case "log":
      S.logLines.push(d.line)
      if (S.logLines.length > 3000) S.logLines.splice(0, S.logLines.length - 3000)
      renderLogSoon()
      break
    case "step-down": {
      const sd = d.stepDown || {}
      banner("warn", `Not enough GPU memory for ${fmt(sd.from)} tokens${sd.shortMiB ? ` (${fmt(sd.shortMiB)} MiB short)` : ""}, retrying with ${fmt(sd.to)}…`, { key: "stepdown", sticky: true })
      refreshStatusSoon()
      break
    }
    case "start-failed": {
      clearBanner("stepdown")
      const orphan = d.owner && /^(ninfer-serve|basalt)\.exe$/i.test(d.owner.image || "")
      banner("error", `Start failed (${d.kind}): ${d.message}`, { key: "start", sticky: true, actions: orphan ? [{ label: "Kill it", onclick: killOrphan }] : [] })
      refreshStatusSoon()
      break
    }
    case "ready":
      onReady()
      break
    case "state":
      if (d.state === "starting") {
        S.live.reset()
        loadMetrics() // a new run resets the history
        loadUsage() // and the run's token counters
      }
      refreshStatusSoon()
      break
    case "server-event": {
      const ev = d.server || {}
      if (ev.kind === "monitor-warn") banner("warn", `Server: ${ev.message}`, { key: "monitor-warn" })
      if (ev.kind === "tool-markup") banner("warn", `Request #${ev.toolMarkup.req}: the model's tool call could not be parsed and was returned as text (${ev.toolMarkup.reason || "malformed"}).`)
      refreshStatusSoon()
      break
    }
    default:
      refreshStatusSoon()
  }
}

function onProxyEvent(e) {
  const d = e.data || {}
  if (e.type === "decode-live") {
    S.live.add(d, Date.now(), S.reqSeen)
    return renderStatsSoon()
  }
  if (e.type === "tool-failure") banner("warn", `${d.replay ? "Replay: " : ""}Proxy saw a failed tool call in a response:\n${d.snippet}`)
  else if (e.type === "strict-retry") banner("info", `The server rejected strict tool arguments; the request was resent without strict.\n${d.message || ""}`)
  else if (e.type === "listen-error") banner("error", `Proxy cannot listen on port ${d.port}: ${d.message}`, { key: "proxy", sticky: true })
  else if (e.type === "listening") clearBanner("proxy")
  refreshStatusSoon()
}

function connectEvents() {
  const es = new EventSource("/api/events")
  es.onmessage = (m) => {
    const e = JSON.parse(m.data)
    if (e.source === "ui" && e.type === "hello") {
      clearBanner("sse")
      refreshStatus() // the hello status has no orphan check
      return
    }
    if (e.source === "server") onServerEvent(e)
    else if (e.source === "proxy") onProxyEvent(e)
    else if (e.source === "tuner") onTunerEvent(e)
    else if (e.source === "app") {
      if (e.type === "metric") return onMetric(e.data || {})
      if (e.type === "models") {
        S.models = e.data.models
        S.tables = e.data.tables || []
        renderModels()
        loadProfiles().then(newModelsBanner).then(refreshCatalog)
      } else if (e.type === "profiles") loadProfiles().then(newModelsBanner).then(loadUsage) // pricing changes the costs
      else if (e.type === "usage") return setUsage(e.data)
      else if (e.type === "usage-error") banner("error", e.data.message, { key: "usage" })
      else if (e.type === "failure-saved") loadFailures().then(() => ($("failures-card").open = true)).catch(() => {})
      else if (e.type === "failure-error") banner("error", e.data.message)
      else if (e.type === "python-prepare") {
        if ($("setup-card").open) loadPyEnvs()
        if (!e.data.done) return
        if (e.data.error) banner("error", `Prepare Python: ${e.data.error}`, { key: "pyenv" })
        else banner("info", "Basalt's Python environment is ready.", { key: "pyenv" })
      }
      refreshStatusSoon()
    }
  }
  es.onerror = () => banner("error", "Lost connection to Infer Hub; retrying…", { key: "sse", sticky: true })
}

// ---------- failed tool calls ----------
async function loadFailures() {
  const list = await api("GET", "/api/failures")
  if (S.status) $("failures-dir").textContent = `${S.status.configDir}\\failures`
  $("failures-empty").classList.toggle("hidden", list.length > 0)
  $("failures-count").textContent = String(list.length)
  $("failures-count").className = `badge${list.length ? " bad" : ""}`
  if (!list.length) return $("failures").replaceChildren()
  const head = el("tr", {}, ...["Time", "Tool", "Reason", ""].map((h) => el("th", { textContent: h })))
  const rows = list.map((f) =>
    el(
      "tr",
      { title: `${f.profileId || "?"} · ${f.stream ? "stream" : "json"}` },
      el("td", { textContent: new Date(f.at).toLocaleString() }),
      el("td", { class: "mono", textContent: f.toolName || "?" }),
      el("td", { class: "bad", textContent: f.reason || "" }),
      el(
        "td",
        { class: "row-actions" },
        el("a", { href: `/api/failures/${encodeURIComponent(f.id)}`, target: "_blank", rel: "noopener", class: "btn sm ghost", textContent: "Open", title: "Open the record (request and response)" }),
        el("button", { class: "btn sm ghost", textContent: "Copy replay", title: "Copy a PowerShell command that resends this request", onclick: () => copyReplay(f.id) }),
        el("button", { class: "btn sm ghost danger", textContent: "Delete", onclick: () => deleteFailure(f.id) }),
      ),
    ),
  )
  $("failures").replaceChildren(el("thead", {}, head), el("tbody", {}, ...rows))
}

async function copyReplay(id) {
  let command
  try {
    command = (await api("GET", `/api/failures/${encodeURIComponent(id)}/replay-command`)).command
  } catch (e) {
    return banner("error", `Replay command: ${e.message}`)
  }
  try {
    await navigator.clipboard.writeText(command)
    banner("info", "Copied:\n" + command)
  } catch {
    banner("info", "Replay command (copy it from here):\n" + command, { sticky: true })
  }
}

async function deleteFailure(id) {
  if (!confirm("Delete this failure record?")) return
  try {
    await api("DELETE", `/api/failures/${encodeURIComponent(id)}`)
    loadFailures()
  } catch (e) {
    banner("error", `Delete: ${e.message}`)
  }
}

// ---------- parameter assistant ----------
const tunerRunning = () => !!(S.status && S.status.tuning)
let tunerWasRunning = false

function renderTunerControls() {
  const running = tunerRunning()
  const selected = S.profiles.find((p) => p.id === S.selectedId)
  // not for Basalt profiles (KV is allocated per request, no max context to find, §3.4) nor
  // llama.cpp (fit places the layers itself, §3.8)
  const eng = selected ? engineOfItem(selected) : "ninfer"
  const basalt = eng !== "ninfer" // the assistant is for ninfer profiles only
  $("tuner-basalt").classList.toggle("hidden", eng !== "basalt")
  $("tuner-llama").classList.toggle("hidden", eng !== "llamacpp")
  $("tuner-body").classList.toggle("hidden", basalt)
  $("btn-open-tuner").classList.toggle("hidden", basalt)
  $("btn-tune").disabled = $("btn-open-tuner").disabled = basalt || running || serverBusy() || !setupReady() || !selected || !selected.modelExists
  $("btn-open-tuner").title = serverBusy() ? "Stop the server first" : ""
  $("btn-tune").title = serverBusy() ? "Stop the server first" : selected && !selected.modelExists ? "Model file not found" : ""
  $("btn-tune-cancel").classList.toggle("hidden", !running)
  for (const id of ["t-target", "t-conc", "t-gran", "t-margin", "t-min", "t-max", "t-bench"]) $(id).disabled = running
  if (tunerWasRunning && !running) loadTuner().catch(() => {})
  tunerWasRunning = running
}

function openTuner(id) {
  if (id && S.profiles.some((p) => p.id === id)) selectProfile(id)
  showTab("profiles")
  setAdvanced(true)
  $("tuner-card").open = true
  $("tuner-card").scrollIntoView({ behavior: "smooth", block: "start" })
}

const secs = (ms) => `${(ms / 1000).toFixed(1)} s`
function probeText(p) {
  const c = fmt(p.context).padStart(9)
  return p.ok
    ? `${c} tokens  fits  (${p.freeMiB == null ? "?" : fmt(p.freeMiB)} MiB free, ${secs(p.ms)})`
    : `${c} tokens  too big${p.shortMiB ? ` (${fmt(p.shortMiB)} MiB short)` : ""} (${secs(p.ms)})`
}

function progressLine(text, cls) {
  const li = el("li", { class: cls || "", textContent: text })
  $("tuner-progress").append(li)
  return li
}

let probeLine = null
function onTunerEvent(e) {
  const d = e.data || {}
  switch (e.type) {
    case "tuner-log":
      S.logLines.push(`[assistant] ${d.line}`)
      if (S.logLines.length > 3000) S.logLines.splice(0, S.logLines.length - 3000)
      renderLogSoon()
      return
    case "tuner-started":
      $("tuner-progress").replaceChildren()
      $("tuner-result").classList.add("hidden")
      progressLine(d.gpu ? `GPU: ${d.gpu.name}, ${fmt(d.gpu.usedBeforeMiB)} of ${fmt(d.gpu.totalMiB)} MiB already in use` : "GPU: unknown (nvidia-smi not available)")
      break
    case "tuner-probe-start":
      probeLine = progressLine(`${fmt(d.context).padStart(9)} tokens … starting`, "run")
      return
    case "tuner-probe": {
      const p = d.probe || {}
      if (probeLine) {
        probeLine.textContent = probeText(p)
        probeLine.className = p.ok ? "ok" : "bad"
      } else progressLine(probeText(p), p.ok ? "ok" : "bad")
      probeLine = null
      return
    }
    case "tuner-found":
      progressLine(`Largest context that starts: ${fmt(d.maxContext)}; recommended: ${fmt(d.context)}`)
      return
    case "tuner-bench-start":
      progressLine(`Measuring speed at ${fmt(d.context)} tokens (${d.n} requests)…`, "run")
      return
    case "tuner-bench":
      progressLine(`  request ${d.n}: ${d.decodeTokS} tok/s`)
      return
    case "tuner-bench-failed":
      progressLine(`Speed measurement failed: ${d.message}`, "bad")
      return
    case "tuner-failed":
      if (probeLine) probeLine.remove()
      probeLine = null
      progressLine(d.kind === "cancelled" ? "Cancelled." : `Failed (${d.kind}): ${d.message}`, "bad")
      break
    case "tuner-done":
      progressLine("Done.", "ok")
      break
  }
  refreshStatusSoon()
}

// Shows the last run (also after a page reload).
async function loadTuner() {
  const t = await api("GET", "/api/tuner")
  if (!$("tuner-progress").children.length && t.profileId) {
    for (const p of t.probes) progressLine(probeText(p), p.ok ? "ok" : "bad")
    if (t.running) probeLine = progressLine(`${fmt(t.context).padStart(9)} tokens … ${t.phase === "bench" ? "measuring speed" : "starting"}`, "run")
    else if (t.error) progressLine(t.error.kind === "cancelled" ? "Cancelled." : `Failed (${t.error.kind}): ${t.error.message}`, "bad")
  }
  if (t.running || t.phase !== "done" || !t.result) {
    $("tuner-result").classList.add("hidden")
    return
  }
  const r = t.result
  const items = [
    ["Largest context", fmt(r.maxContext)],
    ["Recommended", fmt(r.recommendedContext)],
    ["Free VRAM at recommended", r.freeAfterStartMiB == null ? "–" : `${fmt(Math.round(r.freeAfterStartMiB))} MiB`],
    ["Decode speed", r.decodeTokS == null ? "–" : `${r.decodeTokS} tok/s`],
    ["Speculative decoding", r.spec || "server default"],
    ["Model limit", r.ctxTrain ? fmt(r.ctxTrain) : "–"],
    ["Tries", String(r.probes.length)],
  ]
  $("tuner-stats").replaceChildren(...items.map(([k, v]) => tile(k, v)))
  const base = S.profiles.find((p) => p.id === t.profileId)
  if (!$("t-save-name").value)
    $("t-save-name").value = `${base ? base.name : t.profileId} ${r.spec === "none" ? "max context" : "fast"} ${Math.round(r.recommendedContext / 1024)}K`
  $("btn-tune-save").disabled = !!t.saved
  $("btn-tune-save").textContent = t.saved ? `Saved as ${t.saved}` : "Save as profile"
  $("tuner-result").classList.remove("hidden")
}

async function startTuning() {
  const num = (id) => {
    const v = $(id).value.trim()
    return v ? Number(v) : 0
  }
  const body = {
    profileId: S.selectedId,
    target: $("t-target").value,
    maxConcurrency: num("t-conc"),
    granularity: Number($("t-gran").value),
    marginSteps: Number($("t-margin").value),
    minContext: num("t-min"),
    maxContext: num("t-max"),
    bench: { enabled: $("t-bench").checked },
  }
  try {
    if (S.dirty) await saveDraft()
    $("t-save-name").value = ""
    $("tuner-progress").replaceChildren()
    $("tuner-result").classList.add("hidden")
    await api("POST", "/api/tuner/start", body)
  } catch (e) {
    banner("error", `Assistant: ${e.message}`)
  }
  refreshStatus()
}

async function cancelTuning() {
  try {
    await api("POST", "/api/tuner/cancel", {})
  } catch (e) {
    banner("error", `Cancel: ${e.message}`)
  }
  refreshStatus()
}

async function saveTuning() {
  const name = $("t-save-name").value.trim()
  if (!name) return
  const stem = slug(name) || "tuned"
  let id = stem
  for (let i = 2; S.profiles.some((p) => p.id === id); i++) id = `${stem}-${i}`
  try {
    await api("POST", "/api/tuner/save", { id, name })
    await loadProfiles()
    selectProfile(id)
    await loadTuner()
    banner("info", `Saved profile '${name}'.`)
  } catch (e) {
    banner("error", `Save: ${e.message}`)
  }
}

async function loadGpuInfo() {
  try {
    const gs = await api("GET", "/api/gpu")
    S.gpus = gs
    renderStatsSoon()
    $("gpu-info").textContent = gs.map((g) => `${g.name} · ${fmt(g.freeMiB)} of ${fmt(g.totalMiB)} MiB free`).join("; ")
  } catch {
    $("gpu-info").textContent = "GPU info not available (nvidia-smi)"
  }
}

// ---------- chat ----------
// Built-in chat for quick checks of the running model. Requests go to POST /api/chat, which the UI
// server forwards to the proxy (/v1/chat/completions), so they show up in the stats and failure
// capture like any client. Conversations and settings are kept in localStorage only.
const CHAT_KEY = "chat.convs"
const CHAT_SETTINGS_KEY = "chat.settings"
const C = {
  convs: [], // [{id, title, msgs: [{role, content, reasoning, meta, error, stopped}]}], newest first
  cur: null, // id of the open conversation
  settings: { system: "", temperature: null, maxTokens: "" },
  busy: null, // {conv, msg, ctrl} while a reply streams
  pending: [], // attachments for the next message: text {kind, name, size, text}, image {kind, name, size, id, type, width, height}
}

// ---- image store ----
// Images of the chats live in IndexedDB (id -> data: URL); messages keep only the image id, so
// localStorage stays small. IMG.cache holds every known image (pending ones too). Without
// IndexedDB the cache is all there is: images last for the open page only.
const IMG = { cache: new Map(), db: null }
function imgDB() {
  if (!IMG.db)
    IMG.db = new Promise((resolve) => {
      try {
        const r = indexedDB.open("infer-hub-chat", 1)
        r.onupgradeneeded = () => r.result.createObjectStore("images")
        r.onsuccess = () => resolve(r.result)
        r.onerror = r.onblocked = () => resolve(null)
      } catch {
        resolve(null)
      }
    })
  return IMG.db
}
// Runs fn(store) in one transaction; resolves when it completes (false when there is no store).
async function imgTx(mode, fn) {
  const db = await imgDB()
  if (!db) return false
  return new Promise((resolve) => {
    try {
      const tx = db.transaction("images", mode)
      fn(tx.objectStore("images"))
      tx.oncomplete = () => resolve(true)
      tx.onerror = tx.onabort = () => resolve(false)
    } catch {
      resolve(false)
    }
  })
}
// Loads the stored images into the cache and deletes those no chat uses any more.
async function imgLoad() {
  const found = []
  await imgTx("readonly", (st) => {
    const r = st.openCursor()
    r.onsuccess = () => {
      const cur = r.result
      if (!cur) return
      found.push([cur.key, cur.value])
      cur.continue()
    }
  })
  const used = ChatLib.imageIds(C.convs)
  const unused = []
  for (const [id, url] of found) {
    if (used.has(id)) IMG.cache.set(id, url)
    else unused.push(id)
  }
  if (unused.length) await imgDelete(unused)
}
const imgPut = (id, url) => imgTx("readwrite", (st) => st.put(url, id))
function imgDelete(ids) {
  for (const id of ids) IMG.cache.delete(id)
  return imgTx("readwrite", (st) => ids.forEach((id) => st.delete(id)))
}

function chatLoad() {
  try {
    const v = JSON.parse(store(CHAT_KEY) || "[]")
    if (Array.isArray(v)) C.convs = v.filter((c) => c && Array.isArray(c.msgs))
    // a reply cut off by a page reload
    for (const c of C.convs) for (const m of c.msgs) if (m.role === "assistant" && !m.content && !m.reasoning && !m.error) m.error = "Interrupted."
  } catch {}
  try {
    Object.assign(C.settings, JSON.parse(store(CHAT_SETTINGS_KEY) || "{}"))
  } catch {}
  C.cur = C.convs[0] ? C.convs[0].id : null
}
const chatSave = () => store(CHAT_KEY, JSON.stringify(C.convs))
const chatSaveSettings = () => store(CHAT_SETTINGS_KEY, JSON.stringify(C.settings))
const curConv = () => C.convs.find((c) => c.id === C.cur) || null

// Model of the running profile: its model-id, else the server's default (field left out).
function chatModel() {
  const run = runningId()
  const p = run && S.profiles.find((x) => x.id === run)
  const id = p && p.options && p.options["model-id"]
  return { id: id ? String(id) : "", label: id ? String(id) : p ? modelStem(p.model) : "" }
}
const chatReady = () => !!(S.status && S.status.server.state === "ready" && !ChatLib.proxyOff(S.status))
// Image input is on in the running profile (§5.5; Basalt: its `vision` entry option is
// `dynamic`, §3.4).
function chatVision() {
  const run = runningId()
  const p = run && S.profiles.find((x) => x.id === run)
  if (!p || !p.options) return false
  const eng = engineOfItem(p)
  if (eng === "llamacpp") return !!p.options.mmproj // a vision projector is loaded (§3.8)
  return eng === "basalt" ? p.options.vision === "dynamic" : p.options.vision === true
}
// How to turn image input on for the running profile's engine.
function noVision() {
  const run = runningId()
  const p = run && S.profiles.find((x) => x.id === run)
  const eng = engineOfItem(p)
  if (eng === "llamacpp") return "choose an mmproj file in the profile's Server options"
  return eng === "basalt" ? "set vision to dynamic in the profile's Server options" : "Turn on Image input in the profile"
}

function renderChatState() {
  const ready = chatReady()
  const st = S.status
  const m = chatModel()
  $("chat-model").textContent = ready || serverBusy() ? m.label : ""
  const input = $("chat-input")
  input.disabled = !ready
  const off = ChatLib.proxyOff(st)
  input.placeholder = off ? "The proxy is off" : ready ? `Message ${m.label || "the model"}…` : st && st.server.state === "starting" ? "The server is starting…" : "Start a profile to chat"
  $("chat-proxy-off").classList.toggle("hidden", !off)
  $("chat-off").classList.toggle("hidden", off || ready || (st && st.server.state === "starting"))
  $("chat-send").disabled = !ready || !!C.busy
  $("chat-attach-btn").disabled = !ready
  const vision = chatVision()
  $("chat-attach-btn").title = vision ? "Attach text files or images (or drop / paste them here)" : `Attach text files (or drop / paste them here). Images: ${noVision()}.`
  $("chat-send").classList.toggle("hidden", !!C.busy)
  $("chat-stop").classList.toggle("hidden", !C.busy)
  const port = st ? st.settings.proxyPort : ""
  $("chat-hint").textContent = `Enter to send · Shift+Enter for a new line · sent through the proxy (:${port})${vision ? "" : ` · images: ${noVision()}`}`
  $("chat-hint").classList.toggle("hidden", !ready)
}

function renderConvs() {
  const rows = C.convs.map((c) =>
    el(
      "div",
      { class: `conv${c.id === C.cur ? " sel" : ""}`, title: c.title, onclick: () => openConv(c.id) },
      C.busy && C.busy.conv === c ? el("i", { class: "live" }) : null,
      el("span", { textContent: c.title }),
      el("button", { class: "btn ghost icon sm", title: "Delete chat", onclick: (e) => { e.stopPropagation(); deleteConv(c.id) } }, icon("x")),
    ),
  )
  $("chat-convs").replaceChildren(...rows)
}

function openConv(id) {
  C.cur = id
  renderConvs()
  renderMsgs()
  $("chat-input").focus()
}

function newConv() {
  const c = curConv()
  if (c && !c.msgs.length) return openConv(c.id) // reuse an empty chat
  const conv = { id: `c${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`, title: "New chat", msgs: [] }
  C.convs.unshift(conv)
  chatSave()
  openConv(conv.id)
}

function deleteConv(id) {
  const c = C.convs.find((x) => x.id === id)
  if (!c) return
  if (c.msgs.length && !confirm(`Delete chat '${c.title}'?`)) return
  if (C.busy && C.busy.conv === c) C.busy.ctrl.abort()
  C.convs = C.convs.filter((x) => x !== c)
  const ids = ChatLib.imageIds([c])
  if (ids.size) imgDelete([...ids])
  if (C.cur === id) C.cur = C.convs[0] ? C.convs[0].id : null
  chatSave()
  renderConvs()
  renderMsgs()
}

// ---- Markdown rendering (SPEC §5.6) ----
// DOM from ChatLib's parse trees, built with el() / textContent only (no HTML parsing), so model
// output cannot inject markup.

function mdInline(text) {
  const node = (n) => {
    switch (n.type) {
      case "text": return n.text
      case "code": return el("code", { textContent: n.text })
      case "br": return el("br")
      case "strong": case "em": case "del": return el(n.type, {}, ...n.children.map(node))
      case "link": return el("a", { href: n.href, target: "_blank", rel: "noopener noreferrer", class: n.image ? "img" : "", title: n.href }, ...n.children.map(node))
      default: return null
    }
  }
  return ChatLib.parseInline(text).map(node)
}

function mdCode(b) {
  const btn = el("button", { class: "btn sm", textContent: "Copy" })
  btn.onclick = () => navigator.clipboard.writeText(b.text).then(() => { btn.textContent = "Copied"; setTimeout(() => (btn.textContent = "Copy"), 1200) }, () => {})
  return el("div", { class: "pre" }, b.lang ? el("span", { class: "lang", textContent: b.lang }) : null, el("pre", {}, el("code", { textContent: b.text })), btn)
}

// tight: paragraphs of a tight list item render without <p>.
function mdBlock(b, tight = false) {
  switch (b.type) {
    case "heading": return el(`h${b.level}`, {}, ...mdInline(b.text))
    case "paragraph": return tight ? el("span", { class: "tp" }, ...mdInline(b.text)) : el("p", {}, ...mdInline(b.text))
    case "code": return mdCode(b)
    case "hr": return el("hr")
    case "blockquote": return el("blockquote", {}, ...mdBlocks(b.children))
    case "list": {
      const list = el(b.ordered ? "ol" : "ul")
      if (b.ordered && b.start !== 1) list.start = b.start
      for (const it of b.items) {
        const li = el("li", { class: it.task == null ? "" : "task" })
        if (it.task != null) li.append(el("input", { type: "checkbox", checked: it.task, disabled: true }))
        li.append(...mdBlocks(it.children, !b.loose))
        list.append(li)
      }
      return list
    }
    case "table": {
      const cell = (tag, text, i) => {
        const c = el(tag, {}, ...mdInline(text))
        if (b.align[i]) c.style.textAlign = b.align[i]
        return c
      }
      return el("div", { class: "table" }, el("table", {},
        el("thead", {}, el("tr", {}, ...b.header.map((t, i) => cell("th", t, i)))),
        b.rows.length ? el("tbody", {}, ...b.rows.map((r) => el("tr", {}, ...r.map((t, i) => cell("td", t, i))))) : null))
    }
    default: return null
  }
}

function mdBlocks(blocks, tight = false) {
  return blocks.map((b) => mdBlock(b, tight)).filter(Boolean)
}

function renderMarkdown(text) {
  return mdBlocks(ChatLib.parseMarkdown(text))
}

// Reasoning sent inside the content as <think>…</think> (some templates do this) is split off.
function splitThink(content) {
  const m = /^\s*<think>([\s\S]*?)(<\/think>|$)/.exec(content)
  if (!m) return { think: "", text: content }
  return { think: m[1].trim(), text: content.slice(m[0].length).replace(/^\s+/, ""), open: !m[2] }
}

function msgEl(m) {
  const streaming = C.busy && C.busy.msg === m
  if (m.role === "user") {
    const files = (m.attachments || []).map((a) => attachChip(a))
    return el("div", { class: "msg user" }, m.content ? el("div", { class: "bubble", textContent: m.content }) : null, files.length ? el("div", { class: "files" }, ...files) : null)
  }
  const sp = splitThink(m.content || "")
  const think = [m.reasoning || "", sp.think].filter(Boolean).join("\n")
  const node = el("div", { class: `msg assistant${m.error ? " error" : ""}` })
  if (think) {
    const d = el("details", { class: "think" }, el("summary", {}, icon("chev"), streaming && !sp.text && !m.error ? "Thinking…" : "Thinking"), el("div", { textContent: think }))
    d.querySelector("svg").classList.add("chev")
    node.append(d)
  }
  const bubble = el("div", { class: "bubble" })
  if (m.error) bubble.textContent = m.error
  else bubble.append(...renderMarkdown(sp.text))
  if (streaming && !m.error) bubble.append(el("span", { class: "cursor" }))
  if (sp.text || m.error || streaming) node.append(bubble)
  if (m.meta) node.append(el("div", { class: "meta", textContent: m.meta }))
  return node
}

function renderMsgs() {
  const c = curConv()
  $("chat-title").textContent = c ? c.title : "New chat"
  const box = $("chat-msgs")
  if (!c || !c.msgs.length) {
    box.replaceChildren(el("div", { class: "chat-empty" }, el("div", {}, el("b", { textContent: "Start a conversation" }), "Messages go to the running model through the proxy.")))
    return
  }
  const stick = box.scrollHeight - box.scrollTop - box.clientHeight < 40
  // keep the open/closed state of Thinking blocks across re-renders
  const open = [...box.querySelectorAll(".msg")].map((n) => !!(n.querySelector(".think") && n.querySelector(".think").open))
  box.replaceChildren(...c.msgs.map(msgEl))
  box.querySelectorAll(".msg").forEach((n, i) => {
    const d = n.querySelector(".think")
    if (d && open[i]) d.open = true
  })
  if (stick || (C.busy && C.busy.conv === c && C.busy.fresh)) box.scrollTop = box.scrollHeight
  if (C.busy) C.busy.fresh = false
}
let msgsFrame = 0
const renderMsgsSoon = () => {
  if (msgsFrame) return
  msgsFrame = requestAnimationFrame(() => {
    msgsFrame = 0
    renderMsgs()
  })
}

// Request body: system prompt + the visible text of earlier turns (no reasoning, no failed replies).
// Images go as data: URLs from the store; with image input off they are sent as a note instead.
function chatBody(c) {
  const messages = []
  const vision = chatVision()
  const urlOf = (a) => (vision ? IMG.cache.get(a.id) : null)
  if (C.settings.system.trim()) messages.push({ role: "system", content: C.settings.system })
  for (const m of c.msgs) {
    if (m.error || (m.role === "assistant" && C.busy && C.busy.msg === m)) continue
    const content = m.role === "assistant" ? splitThink(m.content || "").text : ChatLib.buildContent(m.content, m.attachments, urlOf)
    if (content.length) messages.push({ role: m.role, content })
  }
  const body = { stream: true, messages }
  const model = chatModel().id
  if (model) body.model = model
  if (C.settings.temperature != null) body.temperature = C.settings.temperature
  const mt = parseInt(C.settings.maxTokens, 10)
  if (mt > 0) body.max_tokens = mt
  return body
}

// Applies one parsed chunk (SSE delta or a whole JSON answer) to the message.
function chatApply(m, j) {
  if (j.error) throw new Error(j.error.message || JSON.stringify(j.error))
  const ch = (j.choices && j.choices[0]) || {}
  const d = ch.delta || ch.message || {}
  const r = d.reasoning_content ?? d.reasoning
  if (typeof r === "string") m.reasoning = (m.reasoning || "") + r
  if (typeof d.content === "string") m.content += d.content
  if (ch.finish_reason) m.finish = ch.finish_reason
  if (j.usage) m.usage = j.usage
}

async function sendChat() {
  const input = $("chat-input")
  const text = input.value.trim()
  const attachments = C.pending
  if ((!text && !attachments.length) || C.busy || !chatReady()) return
  for (const a of attachments) if (a.kind === "image") imgPut(a.id, IMG.cache.get(a.id))
  if (!curConv()) newConv()
  const c = curConv()
  if (!c.msgs.length) c.title = (text || attachments.map((a) => a.name).join(", ")).replace(/\s+/g, " ").slice(0, 48)
  c.msgs.push(attachments.length ? { role: "user", content: text, attachments } : { role: "user", content: text })
  C.pending = []
  attachError("")
  renderAttach()
  const m = { role: "assistant", content: "", reasoning: "" }
  const body = chatBody(c)
  c.msgs.push(m)
  input.value = ""
  input.style.height = ""
  const ctrl = new AbortController()
  C.busy = { conv: c, msg: m, ctrl, fresh: true }
  chatSave()
  renderConvs()
  renderMsgs()
  renderChatState()
  const t0 = performance.now()
  const startedAt = Date.now()
  let first = 0
  try {
    const r = await fetch("/api/chat", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body), signal: ctrl.signal })
    if (!r.ok) {
      const raw = await r.text()
      let msg = raw
      try {
        const j = JSON.parse(raw)
        msg = (j.error && (j.error.message || j.error)) || raw
      } catch {}
      throw new Error(`HTTP ${r.status}: ${String(msg).slice(0, 500)}`)
    }
    if (!(r.headers.get("content-type") || "").includes("text/event-stream")) {
      chatApply(m, await r.json())
      first = performance.now()
    } else {
      const reader = r.body.getReader()
      const dec = new TextDecoder()
      let buf = ""
      for (;;) {
        const { value, done } = await reader.read()
        if (done) break
        buf += dec.decode(value, { stream: true })
        const lines = buf.split("\n")
        buf = lines.pop()
        for (const line of lines) {
          const data = line.replace(/\r$/, "")
          if (!data.startsWith("data:")) continue
          const payload = data.slice(5).trim()
          if (!payload || payload === "[DONE]") continue
          chatApply(m, JSON.parse(payload))
          if (!first && (m.content || m.reasoning)) first = performance.now()
        }
        renderMsgsSoon()
      }
    }
    if (!m.content && !m.reasoning) m.error = "Empty reply."
  } catch (e) {
    if (e.name === "AbortError") m.stopped = true
    else m.error = m.content || m.reasoning ? null : e.message
    if (!m.stopped && !m.error) m.broken = e.message
  }
  const secs = (performance.now() - t0) / 1000
  const done = C.busy && C.busy.msg === m
  if (done) C.busy = null
  chatMeta(m, { secs, startedAt, decodeFrom: first ? (performance.now() - first) / 1000 : 0 })
  chatSave()
  renderConvs()
  renderMsgsSoon()
  renderChatState()
}

// Meta line under a reply: tokens and decode tok/s from the server's stats line for this request
// (the next request sample after the start; the server prints it as the request ends), else from
// the stream's usage and the page's own timing.
function chatMeta(m, { secs, startedAt, decodeFrom }) {
  const parts = () => {
    const s = m.sample
    const tokens = s && s.outputTokens ? s.outputTokens : m.usage && m.usage.completion_tokens
    const tps = s && s.decodeTokS ? s.decodeTokS : tokens && decodeFrom > 0.05 ? Math.round((tokens / decodeFrom) * 10) / 10 : null
    return [tokens ? `${fmt(tokens)} tokens` : null, tps ? `${tps} tok/s` : null, `${secs.toFixed(1)} s`, m.finish === "length" ? "output limit reached" : null, m.stopped ? "stopped" : null, m.broken ? `stream broken: ${m.broken}` : null]
      .filter(Boolean)
      .join(" · ")
  }
  m.meta = m.error ? null : parts()
  if (m.error) return
  const deadline = Date.now() + 3000
  const look = () => {
    const s = S.metrics.requests.find((x) => Date.parse(x.at) >= startedAt - 500 && !chatUsedSamples.has(x.req + x.at))
    if (s) {
      chatUsedSamples.add(s.req + s.at)
      m.sample = { outputTokens: s.outputTokens, decodeTokS: s.decodeTokS }
      m.meta = parts()
      chatSave()
      renderMsgsSoon()
    } else if (Date.now() < deadline) setTimeout(look, 150)
  }
  look()
}
const chatUsedSamples = new Set()

// ---- attachments ----
function attachChip(a, onRemove) {
  if (a.kind === "image") return imageChip(a, onRemove)
  return el(
    "span",
    { class: "attach", title: `${a.name} (${ChatLib.kib(a.size)})` },
    icon("file"),
    el("span", { textContent: a.name }),
    el("small", { textContent: ChatLib.kib(a.size) }),
    onRemove ? el("button", { class: "btn ghost icon", title: "Remove", onclick: onRemove }, icon("x")) : null,
  )
}

// Thumbnail of an image attachment; a click shows it full size. An image no longer stored shows
// as a name chip.
function imageChip(a, onRemove) {
  const url = IMG.cache.get(a.id)
  const info = `${a.name} (${a.width}×${a.height}, ${ChatLib.kib(a.size)})`
  const rm = onRemove ? el("button", { class: "btn ghost icon", title: "Remove", onclick: onRemove }, icon("x")) : null
  if (!url) return el("span", { class: "attach", title: `${info}: image not available` }, icon("file"), el("span", { textContent: a.name }), el("small", { textContent: "not available" }), rm)
  const img = el("img", { src: url, alt: a.name })
  return el("span", { class: "attach thumb", title: info }, el("button", { class: "img", title: info, onclick: () => showImage(url, a.name) }, img), rm)
}

function showImage(url, name) {
  const d = $("img-view")
  const img = d.querySelector("img")
  img.src = url
  img.alt = name
  d.showModal()
}

function renderAttach() {
  const chips = C.pending.map((a, i) =>
    attachChip(a, () => {
      C.pending.splice(i, 1)
      if (a.kind === "image") IMG.cache.delete(a.id)
      renderAttach()
    }),
  )
  $("chat-attach").replaceChildren(...chips)
  $("chat-attach").classList.toggle("hidden", !chips.length)
}

function attachError(text) {
  $("chat-attach-err").textContent = text
  $("chat-attach-err").classList.toggle("hidden", !text)
}

// Reads a picked image, scaled down to MAX_IMAGE_SIDE (WebP / GIF become PNG), as an attachment;
// its data: URL goes to IMG.cache.
async function attachImage(f, type) {
  let bmp
  try {
    bmp = await createImageBitmap(f)
  } catch {
    throw new Error(`${f.name}: cannot read the image`)
  }
  const sz = ChatLib.scaleSize(bmp.width, bmp.height)
  const enc = ChatLib.encodeType(type, sz.scaled)
  let blob = f
  if (enc) {
    const cv = document.createElement("canvas")
    cv.width = sz.width
    cv.height = sz.height
    const ctx = cv.getContext("2d")
    ctx.imageSmoothingQuality = "high"
    ctx.drawImage(bmp, 0, 0, sz.width, sz.height)
    blob = await new Promise((res) => cv.toBlob(res, enc, 0.92))
    if (!blob) throw new Error(`${f.name}: cannot convert the image`)
  }
  bmp.close()
  const mime = enc || type
  const b64 = await new Promise((res, rej) => {
    const r = new FileReader()
    r.onload = () => res(String(r.result).slice(String(r.result).indexOf(",") + 1))
    r.onerror = () => rej(new Error(`${f.name}: cannot read the file`))
    r.readAsDataURL(blob)
  })
  const id = `i${Date.now().toString(36)}${Math.random().toString(36).slice(2, 8)}`
  IMG.cache.set(id, `data:${mime};base64,${b64}`)
  return { kind: "image", name: f.name, size: blob.size, id, type: mime, width: sz.width, height: sz.height }
}

// Reads dropped / pasted / picked files; text files and images (with image input on) are
// attached, the rest reported.
async function attachFiles(files) {
  if (!chatReady()) return
  const errors = []
  for (const f of files) {
    const type = ChatLib.imageType(f.name, f.type)
    if (type) {
      const err = !chatVision() ? `${f.name}: ${noVision()}` : ChatLib.checkImage(f.name, f.size, f.type)
      if (err) {
        errors.push(err)
        continue
      }
      try {
        C.pending.push(await attachImage(f, type))
      } catch (e) {
        errors.push(e.message)
      }
      continue
    }
    if (f.size > ChatLib.MAX_TEXT_BYTES) {
      errors.push(ChatLib.attachText(f.name, { length: f.size }).error) // size check without reading it
      continue
    }
    const r = ChatLib.attachText(f.name, new Uint8Array(await f.arrayBuffer()), f.type)
    if (r.error) errors.push(r.error)
    else C.pending.push(r.attachment)
  }
  attachError(errors.join("\n"))
  renderAttach()
  $("chat-input").focus()
}

function chatSettingsUI() {
  const t = C.settings.temperature
  $("chat-system").value = C.settings.system
  $("chat-temp").value = t == null ? 1 : t
  $("chat-temp-out").textContent = t == null ? "default" : Number(t).toFixed(2)
  $("chat-temp-reset").classList.toggle("hidden", t == null)
  $("chat-temp-hint").textContent = t == null ? "Server / model default. Drag to set." : "Lower = more focused, higher = more varied."
  $("chat-max-tokens").value = C.settings.maxTokens
}

function chatInit() {
  chatLoad()
  imgLoad().then(renderMsgs)
  const view = $("img-view")
  view.onclick = () => view.close()
  const side = store("chat.side")
  $("chat").classList.toggle("no-side", side === "0")
  // wide: the panel is a column, shown unless hidden (kept); narrow: opened below the chat on demand
  $("chat-side-toggle").onclick = () => {
    if (matchMedia("(max-width: 1100px)").matches) return $("chat").classList.toggle("side-open")
    const hidden = $("chat").classList.toggle("no-side")
    store("chat.side", hidden ? "0" : "1")
  }
  $("chat-new").onclick = newConv
  $("chat-send").onclick = sendChat
  $("chat-stop").onclick = () => C.busy && C.busy.ctrl.abort()
  $("chat-to-profiles").onclick = () => showTab("profiles")
  $("chat-attach-btn").onclick = () => $("chat-file").click()
  $("chat-file").onchange = (e) => {
    attachFiles([...e.target.files])
    e.target.value = ""
  }
  const main = document.querySelector(".chat-main")
  const hasFiles = (e) => e.dataTransfer && [...e.dataTransfer.types].includes("Files")
  main.addEventListener("dragover", (e) => {
    if (!hasFiles(e)) return
    e.preventDefault()
    e.dataTransfer.dropEffect = chatReady() ? "copy" : "none"
    main.classList.toggle("drop", chatReady())
  })
  main.addEventListener("dragleave", (e) => {
    if (!main.contains(e.relatedTarget)) main.classList.remove("drop")
  })
  main.addEventListener("drop", (e) => {
    if (!hasFiles(e)) return
    e.preventDefault()
    main.classList.remove("drop")
    attachFiles([...e.dataTransfer.files])
  })
  const input = $("chat-input")
  input.onkeydown = (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault()
      sendChat()
    }
  }
  input.addEventListener("paste", (e) => {
    const files = [...((e.clipboardData && e.clipboardData.files) || [])]
    if (!files.length) return // plain text paste stays as it is
    e.preventDefault()
    attachFiles(files)
  })
  input.oninput = () => {
    input.style.height = "auto"
    input.style.height = `${input.scrollHeight}px`
  }
  $("chat-system").oninput = (e) => {
    C.settings.system = e.target.value
    chatSaveSettings()
  }
  $("chat-temp").oninput = (e) => {
    C.settings.temperature = Number(e.target.value)
    chatSaveSettings()
    chatSettingsUI()
  }
  $("chat-temp-reset").onclick = () => {
    C.settings.temperature = null
    chatSaveSettings()
    chatSettingsUI()
  }
  $("chat-max-tokens").oninput = (e) => {
    C.settings.maxTokens = e.target.value.trim()
    chatSaveSettings()
  }
  chatSettingsUI()
  renderConvs()
  renderMsgs()
}

// ---------- init ----------
async function loadAll() {
  await loadModels()
  await loadProfiles()
  const st = S.status
  const initial = st.server.run && BUSY.includes(st.server.state) ? st.server.run.profileId : st.settings.lastProfileId
  if (!S.selectedId || !S.profiles.some((p) => p.id === S.selectedId)) {
    const first = S.profiles.find((p) => p.modelExists) || S.profiles[0]
    selectProfile(S.profiles.some((p) => p.id === initial) ? initial : first && first.id, { force: true })
  }
  newModelsBanner()
}

async function init() {
  themeIcon()
  chatInit()
  $("btn-theme").onclick = toggleTheme
  for (const t of TABS) $(`tab-btn-${t}`).onclick = () => showTab(t)
  setAdvanced(store("advanced") === "1")
  $("adv-toggle").onchange = (e) => setAdvanced(e.target.checked)
  $("btn-start").onclick = () => (serverBusy() && runningId() === S.selectedId ? stopServer() : startProfile(S.selectedId))
  $("btn-restart").onclick = restartServer
  $("btn-stop").onclick = stopServer
  $("btn-open-tuner").onclick = () => openTuner()
  $("p-filter").oninput = renderProfileList
  $("btn-menu").onclick = (e) => {
    e.stopPropagation()
    $("profile-menu").classList.toggle("hidden")
  }
  document.addEventListener("click", () => $("profile-menu").classList.add("hidden"))
  $("ctx-chips").onclick = (e) => {
    const c = e.target.closest(".chip")
    if (!c) return
    $("f-max-context").value = c.dataset.ctx
    changed()
  }
  $("spec-seg").onclick = (e) => {
    const b = e.target.closest("button")
    if (b) setSpec(b.dataset.on === "1")
  }
  // first run: the dialog cannot be dismissed until both paths are valid
  $("setup-card").addEventListener("cancel", (e) => {
    if (!setupReady()) e.preventDefault()
    else S.settingsOpen = false
  })
  $("btn-save").onclick = () => saveDraft().catch((e) => banner("error", `Save: ${e.message}`, { key: "save", sticky: true }))
  $("btn-new").onclick = () => newProfile(null)
  $("btn-dup").onclick = () => newProfile(S.draft)
  $("btn-del").onclick = deleteProfile
  $("btn-add-opt").onclick = () => {
    S.free.push({ k: "", v: "" })
    renderFree()
    const inputs = $("free-options").querySelectorAll("input")
    if (inputs.length) inputs[inputs.length - 2].focus()
  }
  $("btn-rescan").onclick = $("btn-rescan-list").onclick = rescan
  $("btn-tune").onclick = startTuning
  $("btn-tune-cancel").onclick = cancelTuning
  $("btn-tune-save").onclick = saveTuning
  $("btn-settings").onclick = $("chat-to-settings").onclick = () => {
    S.settingsOpen = true
    renderSetup()
  }
  $("btn-settings-close").onclick = () => {
    S.settingsOpen = false
    renderSetup()
  }
  $("btn-settings-save").onclick = saveSettings
  $("s-start-windows").addEventListener("change", () => startupField.touched())
  for (const id of ["s-serve", "s-models", "s-basalt", "s-basalt-python", "s-llama"]) $(id).addEventListener("input", checkSettingsSoon)
  $("s-basalt").addEventListener("input", showPythonSection)
  for (const b of document.querySelectorAll("#setup-card [data-pick]")) b.onclick = () => browsePath(b)
  $("btn-py-prepare").addEventListener("click", preparePython)
  $("copy-url").onclick = () => navigator.clipboard.writeText($("proxy-url").textContent.split(" ")[0])
  $("log-toggle").onclick = toggleLog
  $("log-filter").onchange = renderLog
  $("log-follow").onchange = renderLog
  $("log-search").oninput = renderLogSoon
  $("log-clear").onclick = () => {
    S.logLines = []
    renderLog()
  }
  // uptime in the Engine head, expiry of a live decode value
  setInterval(() => {
    if ((serverBusy() || S.liveShown) && !$("tab-monitor").classList.contains("hidden")) renderStats()
  }, 1000)
  for (const id of ["f-name", "f-model-id", "f-max-context", "f-sd-step", "f-sd-min", "f-strict-only", "f-notes"])
    $(id).addEventListener("input", changed)
  for (const id of ["f-price-in", "f-price-cached", "f-price-out"])
    $(id).addEventListener("input", () => {
      changed()
      renderUsage()
    })
  $("btn-usage-reset").onclick = resetUsage
  for (const id of ["f-model", "f-vision-residency", "f-sd-enabled", "f-strict"]) $(id).addEventListener("change", changed)
  $("f-spec").addEventListener("change", () => {
    clearUnmet("spec") // draft-tokens needs a drafter
    changed()
  })
  $("f-vision").addEventListener("change", (e) => setVision(e.target.checked))
  // another model may have another family: re-render the memory section from the form
  // (with image input on, a switch to Inkling 2 or Flash-Next moves the vision tower to a
  // residency that family takes)
  $("f-model").addEventListener("change", async () => {
    await redrawDraft()
    const res = $("f-vision-residency")
    const fix = $("f-vision").checked && ChatLib.visionResidencyFix(S.catalog.family, res.value)
    if (fix) {
      res.value = fix
      changed()
    }
  })
  window.addEventListener("beforeunload", (e) => {
    if (S.dirty) e.preventDefault()
  })

  S.status = await api("GET", "/api/status")
  fillSettingsForm()
  renderStatus()
  showTab(serverBusy() ? "monitor" : "profiles")
  if (setupReady()) await loadAll()
  loadFailures()
    .then(() => ($("failures-card").open = $("failures-count").textContent !== "0"))
    .catch((e) => banner("error", `Failed tool calls: ${e.message}`))
  loadTuner().catch(() => {})
  loadGpuInfo()
  await loadMetrics()
  await loadUsage()
  S.logLines = await api("GET", "/api/logs?n=1000")
  renderLog()
  connectEvents()
}

init().catch((e) => banner("error", `Init: ${e.message}`, { sticky: true }))
