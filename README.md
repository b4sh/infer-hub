# infer-hub

A local launcher for `ninfer-serve.exe` (Windows, NVIDIA) shipped as one `.exe`: model profiles,
generated launch files, automatic context step-down on VRAM OOM, a parameter assistant (tuner)
and a strict-tools proxy that makes tool calling reliable for OpenAI-compatible clients
(OpenCode etc.).

infer-hub does not include the inference engine: it runs the `ninfer-serve.exe` binary from
[iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all), which you download separately.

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
2. In the settings view set the path to `ninfer-serve.exe` (checked by running `--version`) and
   the directory with the `*.ninfer` models. The rest of the UI stays disabled until both are valid.
3. Every model gets a default profile (16,384 tokens, no speculative decoding). Use the tuner
   panel to measure the largest context that fits the GPU and save it as a profile.
4. Start a profile and point the client at the proxy: `http://127.0.0.1:8080/v1`.

Configuration, profiles, generated launch files and tool-failure records live in
`%USERPROFILE%\.config\infer-hub\` (`--config-dir DIR` to use another one).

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
