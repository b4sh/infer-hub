# Changelog

## 1.8.1 — 2026-12-26

### Added
- ninfer: Muse Glimmer models are recognized, with the options ninfer takes for them:
  `embedding-residency` with `host` (~2.5 GiB less VRAM on the 30B), the DFlash2 drafter, image input.

### Fixed
- `.ninfer` files of format version 4 are read: model family, MoE / dense and sampling defaults.
  Before, the editor hid `embedding-residency` for them and offered `expert-residency`, which a dense
  model refuses. `embedding-residency` with `host` is now offered for unknown models too.
- Strict tools: when the server refuses the schema of one tool, only that tool is sent without
  strict, not the whole request; the proxy remembers it until the next server start, so later
  requests are not refused again. The banner names the tool and appears once.
- Decode speed, live, on ninfer with a drafter: the tile could show several times the real speed. It
  guessed the tokens per chunk from the previous answer, and a tool call sends many tokens in a few
  chunks. The proxy now asks ninfer for its own figure on every chunk (`timings_per_token`), so the
  first answer after a start has a live value too.
- A failed ninfer start shows the reason instead of `startup failed | starting engine | …`.

## 1.8.0 — 2026-12-24

### Added
- GPU power on the Monitor: a Power tile in the Host group shows the board power of the run's
  GPU (with its limit and the run's mean), and the Tokens tile the profile's total energy. The profile's usage box shows its total energy. Counted per profile in
  `usage.json` (schema 2; an older Infer Hub leaves the file as it is). GPUs that report no power
  to `nvidia-smi` show neither.
- The Monitor's Engine head and the profile cards show whether the model is `MoE` or `dense`,
  read from the model file (all engines). The Expert cache hit tile (Basalt) is shown only for MoE models, or
  once the engine reports a value when the file does not tell.
- Profiles take any option of their engine. Basalt options the runner does not know (such as
  `ple-inflight`) are passed on; the prefixes `engine.`, `server.` and `entry.` pick the section of
  Basalt's launch file. ninfer's `structured-output` can be turned off.
- A 256k button next to Context in the profile editor.
- Sampling section in the profile editor (all engines): default temperature, top-p, top-k, min-p,
  penalties and seed for requests that do not set them. The fields show the values from the model
  file; the profile stores only what you change.
- New fields in Server options: `kv-resident`, `ple-io`, `conversation-cache-mib` and
  `conversation-cache-disk-mib` for Basalt; `kv-headroom-mib`, `max-concurrency` and
  `embedding-residency` for ninfer; `ubatch-size`, `load-mode`, `kv-offload`, `cache-ram`, `n-cpu-moe`,
  `moe-cache-mib` and `n-cpu-ffn` for llama.cpp.
- The parameter assistant works for dense models on Basalt and llama.cpp too, not only on ninfer.
  Basalt is tried with the whole context allocated at start; llama.cpp with `fit off`, all layers
  on the GPU and a test prompt per try (and an image with an `mmproj` on the GPU). Its saved
  llama.cpp profiles keep `fit off`. MoE models on these engines are refused with the reason.

### Changed
- Server options shows only options that change memory use and that the model can use (MoE or
  dense), in groups: Weights, KV cache, Drafter, Images, Reserves and caches. The rest (model ID,
  reasoning defaults, `jinja`, `expert-route-bias`) is in the new Model behavior section. An option
  set in a profile that its model cannot use stays, as a Custom option with a warning; launch files of
  existing profiles do not change.
- A value or option the runner does not expect no longer stops a save or a start of a Basalt or
  ninfer profile: the editor shows a warning, and when the engine refuses it, the start failure
  shows the engine's text. Only options the runner sets itself (`model`, `host`, `port`, …) and
  what cannot be written to the launch file are refused.
- ninfer profiles now start with the sampling values from the model file. ninfer itself ignores
  them and uses its own; the difference shows mostly in replies without thinking (Ternary Bonsai 2.5: temperature
  1 and top-p 0.95 instead of 0.7 and 0.8).
- Option names may be pasted as `--Name_Like_This`.

### Fixed
- The parameter assistant works with ninfer profiles that set `api-key`: its requests send the key.
- A Basalt start whose context does not fit is reported as out of GPU memory, with the MiB missing.
- The assistant's saved ninfer profile keeps the `draft-tokens` it added to `spec` `mtp`; without
  it the profile did not start.
- The Monitor's Engine head (model file, speculative decoding badge), the Draft acceptance
  tile and the GPU of the VRAM and Power tiles follow what the running server was started
  with, not a later edit of its profile.

## 1.7.0 — 2026-12-20

### Added
- llama.cpp as a third engine: `*.gguf` models run on `llama-server.exe` (Settings > Engines,
  optional). Models are found in the models folder and its subfolders; vision projectors,
  drafters and split parts are not listed as models. The default profile uses `--fit on`, flash
  attention, a q8_0 KV cache, 32K context and the model folder's `mmproj` and drafter. The editor
  offers llama-server's main options, pickers for the folder's `mmproj` and drafter files, and
  shows option warnings in the launch preview; any other option is a custom option. The launch
  file is an `.args` file. Usage, prefill and decode speed, draft acceptance and tool calls are
  read from llama-server's log; image input works when an `mmproj` is set. A start that runs out
  of memory steps the context down only with `fit off`. The tuner is for ninfer profiles only.
  The model id in `/v1/models` is the GGUF file name (without `.gguf` and the split suffix)
  unless the profile sets `alias`.

### Changed
- The editor's model list names the engine of every model, ninfer too.

### Fixed
- The OpenCode plugin shows a model's file name, not its whole Windows path.

## 1.6.1 — 2026-12-19

### Added
- Plugins for coding agents in `plugins/`, both named `local-8080`: for OpenCode
  (`plugins/opencode/local-8080.js`) and Pi (`plugins/pi/local-8080.ts`). They connect to Infer Hub
  on port 8080 and register a provider `local` with the served model's name, context window,
  reasoning levels and image support. The README says where to copy them.

### Fixed
- Basalt 0.8.0 and newer (`pyproject.toml` and `uv.lock`, no `requirements.txt`) get their Python
  environment again: before, none was made and `basalt serve` stopped on the system Python's
  missing packages. The app makes it with `uv sync` when `uv` is on `PATH`, else with pip from
  `pyproject.toml`'s dependencies, from a Python that meets its `requires-python` (3.12+ for
  Basalt 0.9.0). Nothing is written into the Basalt install. Settings shows the requirements file
  and installer, also for each environment in the list.
- A Rescan or a settings save that finds new models shows one banner, not two.

## 1.6.0 — 2026-12-16

### Added
- Settings > Startup: "Start with Windows" (a Run entry for the current user) and "Open the web UI
  at start" (on by default; `--no-browser` still wins, the first run always opens it).

### Changed
- New app icon for the exe, the tray and the browser tab; the tray icon shows a green dot while a
  model is served. The UI accent follows the icon's blue in both themes.
- The header shows the engine version only while a server runs.
- Engine badges look alike: `ninfer` is outlined in green like `basalt`, and `basalt` is lowercase.
- Profiles no longer show the misleading "default" source badge.
- A `basalt.exe` left on the server port after a crash is offered as an orphan with a Kill button,
  like `ninfer-serve.exe`; it is also found by its `python.exe` listener.
- Console and proxy messages name the server without assuming the engine.

### Fixed
- The VRAM tile reads the GPU the profile selects, not always GPU 0.
- A saved default profile is no longer marked as new.
- Chat refuses to send while the proxy is not listening, instead of talking to another program
  that holds the proxy port.
- Switching profiles checks the new profile before it stops the running server, so a refused switch
  no longer leaves no server running.
- The launch file no longer gets a max-context the profile does not set.
- Deleting a profile no longer races with starting or stopping it.
- The proxy counts streamed tool calls in responses larger than its 8 MiB capture.
- A `usage.json` that cannot be read or has a newer schema is never overwritten, so token usage is
  not lost; invalid JSON is moved to `usage.json.bad`.
- An `instance.json` left by a crash no longer makes a second start open a stale URL.
- Profile ids ending in `.totals` are refused: a Basalt profile's launch file could clash with
  another profile's counters file, and deleting one removed the other's file.
- Cancelling the tuner just before a probe starts stops that probe.
- The command line picks console mode from flag names only: a value such as `--start console` no
  longer switches to console mode.

## 1.5.0 — 2026-12-08

### Added
- Basalt profiles: `reasoning-effort`, the default for requests that do not set one (Qwen4: `none`,
  `low`, `high`, `xhigh`). Needs Basalt 0.4.1 or newer when set.

## 1.4.0 — 2026-12-07

### Added
- Rescan button above the profile list: finds models added while Infer Hub runs, without opening
  Advanced > Models.

### Changed
- Monitor charts have a fixed time window with the newest data on the right, so new samples no
  longer squeeze the older ones: every chart is a line over the last 5 minutes.
  Decode speed, Prefill, Draft acceptance, Expert cache hit and Requests show a smoothed average,
  so a trend (e.g. the engine getting slower) is visible.
- The log on the Monitor can be collapsed and is collapsed when the page opens.
- Prefill tile: shorter second line, `mean 2,849 tok/s · 1.5K / 0.5 s` (prompt size / time).
- The request history of a run holds 2000 requests (200 before). The means of Prefill and, with
  Basalt, of Draft acceptance and Expert cache hit cover the same 2000.

### Fixed
- Making Basalt's Python environment could fail at the end with "cannot rename … access denied"
  while the Settings showed its progress, or when another program held a file in the folder.

## 1.3.0 — 2026-12-06

### Added
- Settings: "Browse…" buttons open the Windows folder / file dialog for the models directory,
  `ninfer-serve.exe`, `basalt.exe` and `python.exe`.

### Changed
- Settings are in sections: Models, Engines, Python environment and a collapsed Advanced (proxy,
  ports, startup timeout, failed tool calls to keep). Errors show next to Save.
- The proxy switch turns the proxy on and off when the settings are saved. Before, switching it
  off only kept it from starting the next time.

## 1.2.0 — 2026-12-06

### Added
- Live decode speed: while a streamed chat response is generated, the Decode speed tile shows
  its tok/s (the sum of parallel requests), then the server's figure. With a ninfer drafter
  (DSpark, MTP) the live value is an estimate and starts after the first longer response.
- Memory tile: host RAM used / total, free, and the RAM of the server's processes; host RAM is
  shown also when no server runs.
- Prefill tile: prompt processing speed of requests with at least 512 uncached prompt tokens,
  with the mean, the prompt size and the time to first token (Basalt: prefill time).

### Changed
- The Monitor tiles are in three groups: Engine, Host and Clients. The Server tile is gone: the
  Engine group's head shows the engine, profile, model, state and uptime.
- The header stays in one row from 1100 px; in narrower windows its buttons wrap together.

### Fixed
- The VRAM tile no longer shows the last run's value after the server stopped or failed to
  start.
- The Tokens tile no longer shows the previous run's counters until the first request of a new
  run.
- Draft acceptance also counts ninfer requests that used n-gram speculation next to the drafter.

## 1.1.0 — 2026-12-06

### Changed
- Renamed from ninfer-runner to infer-hub: the exe is `infer-hub.exe` and the configuration
  moved to `%USERPROFILE%\.config\infer-hub\`. Settings and profiles are not moved
  automatically: move the old `ninfer-runner` folder there (or use `--config-dir`).
- Runs without a console window by default: an icon in the notification area opens the UI,
  starts / stops favorite profiles, opens the log (`infer-hub.log`) and quits. `--console`
  keeps the old behaviour.
- The profile editor shows the VRAM-saving server options as fields; every other option is a
  Custom option row.
- The launch folder keeps only the files of existing profiles; the tuner's probe files are
  temporary and removed when it ends.
- The dismiss button of a notice is always at its right end.

### Added
- Basalt as a second engine for `*.basalt` models (`basalt.exe`, set in Settings): models in
  the models directory and its direct subfolders, default profiles, a per-family option
  catalog, launch JSON, readiness from `/health`, start errors, RAM warnings and per-request
  draft acceptance / expert cache hit in the Monitor, tool-call markup detection, failure
  records and replay, token usage. Engine badges on models and profiles.
- Basalt's Python: when neither Basalt Python is set nor the install has a `.venv`, the app
  makes an environment for the install's `requirements.txt` (at the first start or with
  Prepare Python in Settings; pip's output in the Monitor, Stop cancels). Settings shows which
  Python a start uses and lists the app's environments.
- Qwen4 (Flash-Next) models: family options, faster defaults, n-gram tables in the model list
  and the profile.
- The model family is read from the `.ninfer` file's manifest instead of its name.

## 1.0.1 — 2026-12-03

### Added
- Favorite profiles: a star on each profile card; favorites are listed first.
- Token usage per profile: requests, input (with cached), output tokens and an estimated cost
  from per-profile prices ($ per 1M tokens, input / cached input / output). Counters survive
  restarts and can be reset. The Monitor has a Tokens tile for the running profile.
- Favicon.

### Changed
- The Start button in the profile editor turns into Stop when that profile is running.
- Usage counters are shown as cards; Reset counters is a regular button.
- `replay --no-strict` sends `X-Infer-Hub-No-Strict`, so the proxy does not mark the tools
  strict again.
- README notes that `ninfer-serve.exe` comes from iamwavecut/ninfer-all.

## 1.0.0 — 2026-12-03

First release. infer-hub is a local launcher for `ninfer-serve.exe` (Windows, NVIDIA). It ships
as one self-contained `.exe` (Go standard library only, UI embedded, no installer).

### Server and profiles
- On first run, set the path to `ninfer-serve.exe` (checked with `--version`) and to the models
  directory. Every `*.ninfer` model gets a default profile (16,384 tokens, no speculative decoding).
- Profiles are stored as JSON in `%USERPROFILE%\.config\infer-hub\` (or `--config-dir`). Each
  start writes a launch file (`key = value` ini) and runs `ninfer-serve --config <file>`.
- Start, stop and restart a single server, with readiness detection, a startup timeout, a port
  check and orphan cleanup.
- When the server runs out of VRAM at startup, the context is stepped down automatically.
- Memory / context options come from a per-model-family catalog, with launch validation (KV cache,
  `loop-kv`, etc.).
- Vision options: `vision`, `vision-residency`, `vision-max-merged`.

### Tool calling
- The server always runs with `structured-output`. An OpenAI-compatible proxy (default
  `http://127.0.0.1:8080/v1`) marks function tools `strict: true`. It retries without strict on a
  strict-related HTTP 400 and supports SSE streaming and client aborts.
- When a reply contains raw tool markup, the proxy stores a full failure record (request, effective
  ini and argv, versions, analysis). The newest 50 records are kept.
- `infer-hub replay <failure.json|id>` resends a captured failure. Exit codes: 0 (clean),
  1 (markup seen), 2 (error).

### Parameter assistant (tuner)
- Measures the largest context that fits the GPU, with and without speculative decoding. Runs
  are cancellable.
- Runs a benchmark and saves the result as a profile, including the measured context with vision
  enabled.

### Web UI (`http://127.0.0.1:8090`)
- The header shows the version, the server state and the client URL. Settings open in a dialog.
- **Profiles**: a basic and an Advanced editor, the memory / context section and the tuner panel.
- **Monitor**: live tiles over SSE (VRAM, decode speed, draft acceptance, requests, tool calls,
  errors), some with background charts. Also a failed tool calls table and a filterable log.
- **Chat**: talks to the running model through the proxy. Supports text and image attachments
  (up to 64 MiB per request) and Markdown rendering (headings, lists, code blocks, tables, links).

### Command line
```
infer-hub [--ui-port N] [--config-dir DIR] [--no-browser] [--start PROFILE]
infer-hub replay <failure.json|id> [--count N] [--url URL] [--no-strict] [--config-dir DIR]
infer-hub --version
```

### Requirements
- Windows x64, NVIDIA GPU, and `ninfer-serve.exe` with `*.ninfer` models (not included).
- Everything binds to 127.0.0.1.
