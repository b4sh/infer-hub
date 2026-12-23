package engine

import (
	"path/filepath"

	"infer-hub/internal/config"
	"infer-hub/internal/launch"
	"infer-hub/internal/logparse"
	"infer-hub/internal/memopts"
	"infer-hub/internal/proxy"
)

// ninfer: ini launch file, ninfer-serve --config ini --host --port, its log format (§3).
type ninfer struct{ config.NinferModels }

func (ninfer) Name() string    { return "ninfer" }
func (ninfer) ExeName() string { return "ninfer-serve.exe" }

func (ninfer) Family(modelPath string) string        { return memopts.Family(modelPath) }
func (ninfer) MoE(modelPath string) *bool            { return memopts.MoE(modelPath) }
func (ninfer) Catalog(family string) []memopts.Entry { return memopts.For(family) }

func (ninfer) Validate(p *config.Profile) error { return launch.Validate(p) }

func (ninfer) Warnings(p *config.Profile, modelsDir string) []string {
	path := p.ModelPath(modelsDir)
	kind, opts := kindWarnings(Ninfer, p.Options, path)
	return append(kind, launch.Warnings(opts, modelsDir, path)...)
}

func (ninfer) Sampling(modelPath string) map[string]float64 { return memopts.Sampling(modelPath) }

func (ninfer) LaunchExt() string { return ".ini" }

func (ninfer) Build(in launch.Input) (*launch.Launch, error) { return launch.Build(in) }

func (ninfer) Write(in launch.Input, path string) (*launch.Launch, error) {
	return launch.Write(in, path)
}

func (ninfer) Command(st config.Settings) Cmd { return Cmd{Exe: st.NinferServe} }

func (ninfer) Argv(c Cmd) []string { return launch.Argv(c.Exe, c.LaunchPath, c.Port) }

// Dir: ninfer-serve runs in its own directory.
func (ninfer) Dir(exe string) string { return filepath.Dir(exe) }

func (ninfer) Env(base []string) []string { return base }

func (ninfer) Parse(line string) *logparse.Event { return logparse.Parse(line) }

func (ninfer) HealthPath() string { return "" }

func (ninfer) ToolMarker(string) string                            { return proxy.Marker }
func (ninfer) ContextKey() string                                  { return "max-context" }
func (ninfer) UnsetContext(*config.Profile, string) (int, bool)    { return 0, false }
func (ninfer) NormalizeOptions(opts map[string]any) map[string]any { return launch.NormalizeKeys(opts) }
func (ninfer) BareOptions(opts map[string]any) map[string]any      { return launch.NormalizeKeys(opts) }
func (ninfer) StepDown(map[string]any) bool                        { return true }
func (ninfer) LogsToolCalls() bool                                 { return true }
