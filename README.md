<p align="center">
  <img src="assets/icon.png" alt="infer-hub icon" width="256" height="256">
</p>

# infer-hub

A local launcher for local LLM servers on Windows with NVIDIA GPUs, shipped as one `.exe`: model
profiles, generated launch files, automatic context step-down on VRAM OOM, a parameter
assistant (tuner), a chat tab, token usage per profile and a strict-tools proxy that makes tool
calling reliable for OpenAI-compatible clients (OpenCode etc.).

It runs one of two engines, chosen by the model file:

- `*.ninfer` models: `ninfer-serve.exe` from
  [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all).
- `*.basalt` models: `basalt.exe` from [jesdga95/basalt](https://github.com/jesdga95/basalt)
  (optional).

infer-hub does not include either engine; download them separately.

![infer-hub Monitor tab](assets/screenshot-monitor.png)

## Build

Needs Go (standard library only, no CGO):

```powershell
winget install GoLang.Go
```

```powershell
scripts/build.ps1
```

The script runs `go vet ./...`, `go test ./...` and builds `dist/infer-hub.exe`
(`-SkipTests` skips the tests, `-Version X` sets the version; default `git describe`).

## First run

1. Start `dist/infer-hub.exe`. It prints the UI URL (default `http://127.0.0.1:8090`) and
   opens the browser.
2. In the settings view choose the models directory and `ninfer-serve.exe` (checked by running
   `--version`); **Browse…** opens the Windows dialog. The rest of the UI stays disabled until both are valid. Basalt is
   optional and set later in Settings (see below).
3. Every `*.ninfer` model gets a default profile (16,384 tokens, no speculative decoding;
   Qwen4 models get their own defaults and a matching n-gram table when one is there). Use
   the tuner panel to measure the largest context that fits the GPU and save it as a profile.
4. Start a profile and point the client at the proxy: `http://127.0.0.1:8080/v1`. Ports and the
   proxy's on/off switch are in Settings, Advanced; with the proxy off, clients and the Chat tab
   cannot connect.

Configuration, profiles, generated launch files and tool-failure records live in
`%USERPROFILE%\.config\infer-hub\` (`--config-dir DIR` to use another one).

## Basalt

Set the path to `basalt.exe` in Settings (the `bin\basalt.exe` of an unpacked release or a
source build). `*.basalt` models in the models directory and in its direct subfolders get a
default profile (32,768 tokens; Basalt allocates the KV cache per request, so there is no
step-down and no tuner for them).

`basalt serve` needs a Python 3.10+ with the packages of the install's `requirements.txt`. The
Python is chosen in this order:

1. **Python** in Settings (Python environment), when set.
2. `.venv\Scripts\python.exe` of the install, when it exists.
3. An environment infer-hub makes itself in `%USERPROFILE%\.config\infer-hub\basalt-venv\`
   (one per `requirements.txt`). It is made at the first start of a Basalt profile, or with
   **Prepare Python** in Settings: `python -m venv` and `pip install -r requirements.txt` from
   the newest Python 3.10+ the `py` launcher lists (else `python.exe` on `PATH`). This needs
   the network once (PyPI) and about 90 MB of disk; the Monitor shows pip's output and Stop
   cancels it. Settings lists these environments and deletes the ones no install uses.

## Command line

```
infer-hub [--ui-port N] [--config-dir DIR] [--no-browser] [--start PROFILE] [--console]
infer-hub replay <failure.json|id> [--count N] [--url URL] [--no-strict] [--config-dir DIR]
infer-hub --version
```

`replay` resends a captured tool-call failure and exits 0 (no markup), 1 (markup seen) or 2
(usage / setup error).

By default the app runs without a console window (start it from a shortcut): it shows an icon in
the notification area and opens the UI in the browser. Click the icon to open the UI; its menu
starts / stops favorite profiles, opens the log (`infer-hub.log` in the config directory) and
the config folder, and Quit stops the server and exits. Starting it again while it runs opens the
UI of the running instance (and passes `--start` to it).

`--console` runs it in a console window instead: status lines on the console,
Ctrl+C or closing the console stops the server. `--version`, `--help` and `replay` always print to
the console. The exe is a GUI program, so PowerShell and cmd return to the prompt without waiting
for it; to wait for the output use `start /wait infer-hub ...` (cmd) or
`infer-hub ... | Out-Host` (PowerShell).

## Tests

```powershell
go test ./...
```

## License

[MIT](LICENSE)
