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

func (llamaEngine) Catalog(family string) []memopts.Entry { return llamacpp.Catalog(family) }

func (llamaEngine) Validate(p *config.Profile, modelsDir string) error {
	return llamacpp.Validate(p, modelsDir)
}

func (llamaEngine) Warnings(p *config.Profile, modelsDir string) []string {
	return llamacpp.Warnings(p.Options, modelsDir, p.ModelPath(modelsDir))
}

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

func (llamaEngine) Parse(line string) *logparse.Event { return nil }

func (llamaEngine) HealthPath() string { return "/health" }

func (llamaEngine) ToolMarker() string  { return "" }
func (llamaEngine) LogsToolCalls() bool { return false }
