package engine

import (
	"fmt"
	"strconv"

	"infer-hub/internal/basalt"
	"infer-hub/internal/config"
	"infer-hub/internal/launch"
	"infer-hub/internal/logparse"
	"infer-hub/internal/memopts"
	"infer-hub/internal/proxy"
)

// Basalt is the Basalt engine (§3.4): launch JSON + `basalt.exe serve --config`, its option
// catalog and log parsing; ready = /health 200 or the weights line.
var Basalt Engine = basaltEngine{}

type basaltEngine struct{ basalt.Models }

func (basaltEngine) Name() string    { return "basalt" }
func (basaltEngine) ExeName() string { return config.BasaltExeName }

func (basaltEngine) Family(modelPath string) string { return basalt.Family(modelPath) }

func (basaltEngine) MoE(modelPath string) *bool { return basalt.MoE(modelPath) }

func (basaltEngine) Catalog(family string) []memopts.Entry { return basalt.Catalog(family) }

func (basaltEngine) Validate(p *config.Profile) error { return basalt.Validate(p) }

func (basaltEngine) Warnings(p *config.Profile, modelsDir string) []string {
	path := p.ModelPath(modelsDir)
	kind, opts := kindWarnings(Basalt, p.Options, path)
	return append(kind, basalt.Warnings(opts, basalt.Family(path))...)
}

func (basaltEngine) Sampling(modelPath string) map[string]float64 { return basalt.Sampling(modelPath) }

func (basaltEngine) LaunchExt() string { return ".json" }

func (basaltEngine) Build(in launch.Input) (*launch.Launch, error) { return basalt.Build(in) }

func (basaltEngine) Write(in launch.Input, path string) (*launch.Launch, error) {
	return basalt.Write(in, path)
}

func (basaltEngine) Command(st config.Settings) Cmd {
	return Cmd{Exe: st.BasaltExe, Python: st.BasaltPythonPath()}
}

func (basaltEngine) Argv(c Cmd) []string { return basalt.Argv(c.Exe, c.LaunchPath, c.Python) }

func (basaltEngine) Dir(exe string) string { return basalt.Dir(exe) }

// Env: unchanged; the build links CUDA statically, so PATH is not touched (§3.4).
func (basaltEngine) Env(base []string) []string { return base }

func (basaltEngine) Parse(line string) *logparse.Event { return basalt.Parse(line) }

// HealthPath: Basalt answers 503, then 200 with `"loaded": false` while the weights load, then
// 200 with `"loaded": true` (§3.4, 21.10).
func (basaltEngine) HealthPath() string { return "/health" }

func (basaltEngine) ToolMarker(string) string { return proxy.BasaltMarker }
func (basaltEngine) ContextKey() string       { return "max-context" }

// UnsetContext: a max-context moved to another section by a prefix (`entry.max-context`) is the
// engine's; the number in it when it is one.
func (basaltEngine) UnsetContext(p *config.Profile, _ string) (int, bool) {
	v, ok := basalt.BareNames(p.Options)["max-context"]
	if !ok {
		return 0, false
	}
	n, err := strconv.Atoi(fmt.Sprint(v))
	if err != nil || n < 0 {
		n = 0
	}
	return n, true
}

func (basaltEngine) NormalizeOptions(opts map[string]any) map[string]any {
	return basalt.NormalizeKeys(opts)
}
func (basaltEngine) BareOptions(opts map[string]any) map[string]any { return basalt.BareNames(opts) }

// StepDown: never. The KV grows with the conversation, so a smaller context is no remedy the
// runner should pick by itself (§3.4); the error names the option to lower.
func (basaltEngine) StepDown(map[string]any) bool { return false }
func (basaltEngine) LogsToolCalls() bool          { return false }
