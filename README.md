<p align="center">
  <img src="assets/icon.png" alt="infer-hub icon" width="256" height="256">
</p>

# infer-hub

**Your local LLMs, one click away.** Infer Hub is a launcher for running large language models on
your own Windows PC with an NVIDIA GPU. Pick a model, press Start, and your coding agent or chat
app has an OpenAI-compatible endpoint a few seconds later. No command lines to remember, no batch
files to keep in sync, no installer: just one `.exe`.

![infer-hub Monitor tab](assets/screenshot-monitor.png)

## Why Infer Hub

Local inference engines are fast, but running them by hand means long command lines, trial and
error with context sizes and a terminal window you must not close. Infer Hub takes care of that,
so a model is there when you need it and gone when you don't.

- **Models on demand.** Start a model when you sit down to work, stop it to give the GPU back to
  a game or a render. Switching models is one click.
- **Three engines.** [ninfer](https://github.com/iamwavecut/ninfer-all) for `*.ninfer` models,
  [Basalt](https://github.com/jesdga95/basalt) for `*.basalt` models and
  [llama.cpp](https://github.com/ggml-org/llama.cpp) (`llama-server.exe`) for `*.gguf` models.
  Infer Hub picks the engine from the model file.
- **Many profiles per model.** Keep a long-context profile for agent work next to a fast one for
  chat, each with its own context size, speculative decoding and engine options.
- **Fits your GPU.** The built-in tuner measures the largest context your VRAM holds, and a start
  that runs out of VRAM steps the context down by itself instead of failing.
- **Tray control.** Infer Hub lives in the notification area: start and stop your favorite
  profiles straight from the tray menu, a green dot shows when a model is served. It can start
  with Windows.
- **Reliable tool calls.** A built-in proxy keeps tool calling clean for agents such as OpenCode
  and Pi, records the calls that still fail and lets you replay them.
- **See what happens.** The Monitor shows decode and prefill speed, draft acceptance, VRAM, RAM
  and GPU power live; token usage and the GPU energy it took are counted per profile; the Chat
  tab lets you try a model at once.
- **Agent plugins.** Ready-made plugins for OpenCode and Pi set up the model name and context
  window for you.

## Quick start

### 1. Download

- **Infer Hub:** `infer-hub.exe` from the
  [latest release](https://github.com/b4sh/infer-hub/releases/latest).
- **Engines** (separate downloads, Infer Hub does not include them):
  - [ninfer-all](https://github.com/iamwavecut/ninfer-all) for `*.ninfer` models.
  - [Basalt](https://github.com/jesdga95/basalt) for `*.basalt` models (optional).
  - [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) for `*.gguf` models (optional; a
    Windows CUDA build with `llama-server.exe`).
- **Models:** `*.ninfer`, `*.basalt` and `*.gguf` model files.

Needs Windows x64 and an NVIDIA GPU.

### 2. Lay out your folders

One folder for everything keeps it easy to back up and to update. For example:

```
C:\LocalAI\
├── infer-hub.exe
├── engines\
│   ├── ninfer\          ← unpacked ninfer-all release (ninfer-serve.exe)
│   ├── basalt\          ← unpacked Basalt release (bin\basalt.exe)
│   └── llamacpp\        ← unpacked llama.cpp release (llama-server.exe)
└── models\
    ├── Qwen4-9B.ninfer           ← *.ninfer files go directly here
    ├── Qwen4-35B-A3B\            ← a Basalt model pack may keep its own folder
    │   └── Qwen4-35B-A3B.basalt
    └── Muse-Glimmer-GGUF\        ← a GGUF model in its own folder, with its sidecars
        ├── Muse-Glimmer-UD-IQ3_XXS.gguf
        ├── mmproj-Muse-Glimmer-Q4_K_M.gguf   ← vision projector (image input)
        └── dflash-Muse-Glimmer-Q4_K_M.gguf   ← drafter (speculative decoding)
```

To update an engine, unpack the new release next to the old one and change the path in Settings.
To update Infer Hub, quit it from the tray and replace `infer-hub.exe`; your settings and
profiles are kept.

### 3. Run Infer Hub

1. Start `infer-hub.exe`. The UI opens in your browser (`http://127.0.0.1:8090`) and the icon
   appears in the notification area. The exe is not code-signed, so Windows SmartScreen may warn
   at the first start.
2. In Settings choose the models folder (`C:\LocalAI\models`) and `ninfer-serve.exe`
   (`C:\LocalAI\engines\ninfer\ninfer-serve.exe`). For Basalt models also set `basalt.exe`
   (`C:\LocalAI\engines\basalt\bin\basalt.exe`), for GGUF models `llama-server.exe`
   (`C:\LocalAI\engines\llamacpp\llama-server.exe`).
3. Every model gets a default profile. Press **Start** on one, or use the tuner first to find the
   largest context that fits your GPU and save it as a profile.
4. Point your client at `http://127.0.0.1:8080/v1`. That's it.

Optional: in Settings > Startup turn on **Start with Windows**, and mark your favorite profiles to
start them from the tray menu.

## Use it with your coding agent

The [`plugins`](plugins) folder has a plugin for two agents. Both are called `local-8080`: they
connect to Infer Hub on port 8080, read the served model's name, context window, reasoning levels
and image support, and register a provider named `local`. No model list to edit by hand.

| Agent | Plugin | Copy to (all projects) | or (one project) |
|---|---|---|---|
| [OpenCode](https://opencode.ai) | [`plugins/opencode/local-8080.js`](plugins/opencode/local-8080.js) | `%USERPROFILE%\.config\opencode\plugins\` | `.opencode\plugins\` |
| [Pi](https://github.com/badlogic/pi-mono) | [`plugins/pi/local-8080.ts`](plugins/pi/local-8080.ts) | `%USERPROFILE%\.pi\agent\extensions\` | `.pi\extensions\` |

The OpenCode plugin checks the server again every 30 seconds, so switching the model in Infer Hub
shows up without a restart; its port, context and refresh interval can be changed (see the
comment at the top of the file). Pi reads the model at start: restart Pi after switching models.

Any other OpenAI-compatible client works too: base URL `http://127.0.0.1:8080/v1`, any API key.

## Good to know

**Where things live.** Settings, profiles, generated launch files and failed tool-call records
are in `%USERPROFILE%\.config\infer-hub\` (`--config-dir DIR` to use another one). The tray menu
opens this folder and the log.

**Ports.** UI 8090, proxy 8080 (for clients), engine 8081. Change them in Settings > Advanced.

**Basalt and Python.** `basalt serve` needs Python with the packages the Basalt install names:
`pyproject.toml` and `uv.lock` from Basalt 0.8.0 on (Python 3.12+), `requirements.txt` before
(Python 3.10+). Infer Hub uses, in this order: the Python set in Settings, the `.venv` of the
Basalt install, or an environment it makes itself (with **Prepare Python** in Settings or at the
first start of a Basalt profile). It makes that environment with
[uv](https://docs.astral.sh/uv/) from `uv.lock` when `uv` is on `PATH`, else with pip; the Python
it starts from comes from the `py` launcher or `python.exe` on `PATH`. Making it needs the network
once and 60–90 MB of disk; Settings shows which file and installer it uses.

**llama.cpp.** A `*.gguf` model's default profile uses `--fit on` (llama-server places the
layers in the free GPU memory itself), flash attention, a q8_0 KV cache, one slot and 32K
context, plus the vision projector (`mmproj*`) and drafter (`dflash*`, `mtp*`, …) found in the
model's folder; with both, the projector runs on the CPU so the drafter fits. Keep a context
size set when a drafter is used: without one, fit gives all free GPU memory to the context and
the drafter no longer fits. Sidecar files and
split parts (`-00002-of-…`) are not listed as models. Any other `llama-server` option can be
added as a custom option (`true` = `--name`, `false` = `--no-name`).

**Parameter assistant (the tuner).** It works for every ninfer model and for dense models on Basalt
and llama.cpp; with a mixture-of-experts model there the experts take the VRAM the context leaves,
so there is no largest context to find. On llama.cpp each try also sends a prompt, because a start
alone does not prove the fit, and the saved profile runs with `fit off` and all layers on the GPU.
With several parallel requests llama.cpp splits the context among them; the result shows the
context per request.

**Engine options.** In a profile's Advanced view, Server options lists what changes the use of
VRAM, RAM or SSD, limited to what the model can use: options for mixture-of-experts models are not
shown for a dense one, and the other way round. Model behavior holds the defaults for reasoning
and the chat template. Anything else the engine accepts goes in Custom options.

**GPU power and energy.** The Monitor's Power tile shows the GPU's board power from
`nvidia-smi`, and the Tokens tile the profile's total energy, kept across restarts like its tokens
(model load and idle time included). Only the GPU is measured, not the CPU or the rest of the computer.
GPUs that report no power to `nvidia-smi` (some laptop GPUs) show neither.

**Command line.**

```
infer-hub [--ui-port N] [--config-dir DIR] [--no-browser] [--start PROFILE] [--console]
infer-hub replay <failure.json|id> [--count N] [--url URL] [--no-strict] [--config-dir DIR]
infer-hub --version
```

`--start PROFILE` starts a profile right away; starting the exe again while it runs opens the UI
of the running instance (and passes `--start` to it). `--console` runs it in a console window
instead of the tray. `replay` resends a captured tool-call failure and exits 0 (no markup), 1
(markup seen) or 2 (usage / setup error). The exe is a GUI program, so to wait for its output use
`start /wait infer-hub ...` (cmd) or `infer-hub ... | Out-Host` (PowerShell).

## Build from source

Needs Go (standard library only, no CGO):

```powershell
winget install GoLang.Go
```

```powershell
scripts/build.ps1
```

The script runs `go vet ./...` and `go test ./...` and builds `dist/infer-hub.exe`
(`-SkipTests` skips the tests, `-Version X` sets the version; default `git describe`).

## License

[MIT](LICENSE)
