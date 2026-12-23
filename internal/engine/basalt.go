package engine

import (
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

func (basaltEngine) Validate(p *config.Profile, modelsDir string) error {
	return basalt.Validate(p, modelsDir)
}

func (basaltEngine) Warnings(*config.Profile, string) []string { return nil }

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

func (basaltEngine) ToolMarker(string) string                            { return proxy.BasaltMarker }
func (basaltEngine) ContextKey() string                                  { return "max-context" }
func (basaltEngine) UnsetContext(*config.Profile, string) (int, bool)    { return 0, false }
func (basaltEngine) NormalizeOptions(opts map[string]any) map[string]any { return opts }
func (basaltEngine) StepDown(map[string]any) bool                        { return true }
func (basaltEngine) LogsToolCalls() bool                                 { return false }
