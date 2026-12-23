package engine

import (
	"infer-hub/internal/config"
	"infer-hub/internal/launch"
	"infer-hub/internal/llamacpp"
	"infer-hub/internal/logparse"
	"infer-hub/internal/memopts"
)

// Llama is the llama.cpp engine (§3.8): `llama-server.exe -m … --host --port <options>`, the
// argv kept in `<id>.args`. Its id is "llamacpp" (API, CSS classes); the UI shows "llama.cpp".
var Llama Engine = llamaEngine{}

type llamaEngine struct{ llamacpp.Models }

func (llamaEngine) Name() string    { return "llamacpp" }
func (llamaEngine) ExeName() string { return config.LlamaServerExeName }

func (llamaEngine) Family(modelPath string) string { return llamacpp.Family(modelPath) }

func (llamaEngine) MoE(modelPath string) *bool { return llamacpp.MoE(modelPath) }

func (llamaEngine) Catalog(family string) []memopts.Entry { return llamacpp.Catalog(family) }

func (llamaEngine) Validate(p *config.Profile) error {
	return llamacpp.Validate(p)
}

func (llamaEngine) Warnings(p *config.Profile, modelsDir string) []string {
	path := p.ModelPath(modelsDir)
	kind, opts := kindWarnings(Llama, p.Options, path)
	return append(kind, llamacpp.Warnings(opts, modelsDir, path)...)
}

func (llamaEngine) Sampling(modelPath string) map[string]float64 { return llamacpp.Sampling(modelPath) }

func (llamaEngine) LaunchExt() string { return ".args" }

func (llamaEngine) Build(in launch.Input) (*launch.Launch, error) { return llamacpp.Build(in) }

func (llamaEngine) Write(in launch.Input, path string) (*launch.Launch, error) {
	return llamacpp.Write(in, path)
}

func (llamaEngine) Command(st config.Settings) Cmd { return Cmd{Exe: st.LlamaServerExe} }

// Argv: the exe and the launch's arguments (the port is among them).
func (llamaEngine) Argv(c Cmd) []string { return llamacpp.Argv(c.Exe, c.Args) }

func (llamaEngine) Dir(exe string) string { return llamacpp.Dir(exe) }

// Env: unchanged (§3.8).
func (llamaEngine) Env(base []string) []string { return base }

func (llamaEngine) Parse(line string) *logparse.Event { return llamacpp.Parse(line) }

func (llamaEngine) HealthPath() string { return "/health" }

// ToolMarker: Muse Glimmer's `<|message|>`, else Hermes / Qwen's `<tool_call>` (36.1).
func (llamaEngine) ToolMarker(family string) string { return llamacpp.ToolMarker(family) }
func (llamaEngine) ContextKey() string              { return "ctx-size" }

// UnsetContext: without ctx-size fit on picks the context (known from the log), fit off takes the
// model's trained context (§3.8).
func (llamaEngine) UnsetContext(p *config.Profile, modelsDir string) (int, bool) {
	return llamacpp.UnsetContext(p.Options, p.ModelPath(modelsDir)), true
}

func (llamaEngine) NormalizeOptions(opts map[string]any) map[string]any {
	return llamacpp.NormalizeKeys(opts)
}

// StepDown: only with fit off; fit (on by default) fits the model itself (§3.8).
func (llamaEngine) StepDown(opts map[string]any) bool { return llamacpp.FitOff(opts) }
func (llamaEngine) LogsToolCalls() bool               { return false }

func (llamaEngine) BareOptions(opts map[string]any) map[string]any {
	return llamacpp.NormalizeKeys(opts)
}
