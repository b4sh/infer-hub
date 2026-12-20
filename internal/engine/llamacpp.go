package engine

import (
	"fmt"

	"infer-hub/internal/config"
	"infer-hub/internal/launch"
	"infer-hub/internal/llamacpp"
	"infer-hub/internal/logparse"
	"infer-hub/internal/memopts"
)

// Llama is the llama.cpp engine (§3.8), named "llamacpp" (an id for CSS classes and the API; the UI shows "llama.cpp"): `llama-server.exe -m … --host --port <options>`.
var Llama Engine = llamaEngine{}

type llamaEngine struct{ llamacpp.Models }

func (llamaEngine) Name() string    { return "llamacpp" }
func (llamaEngine) ExeName() string { return config.LlamaServerExeName }

func (llamaEngine) Family(modelPath string) string { return llamacpp.Family(modelPath) }

func (llamaEngine) Catalog(family string) []memopts.Entry { return nil }

func (llamaEngine) Validate(p *config.Profile, modelsDir string) error { return nil }

func (llamaEngine) LaunchExt() string { return ".args" }

var errNotYet = fmt.Errorf("llama.cpp launch is not built yet")

func (llamaEngine) Build(in launch.Input) (*launch.Launch, error) { return nil, errNotYet }

func (llamaEngine) Write(in launch.Input, path string) (*launch.Launch, error) {
	return nil, errNotYet
}

func (llamaEngine) Command(st config.Settings) Cmd { return Cmd{Exe: st.LlamaServerExe} }

func (llamaEngine) Argv(c Cmd) []string { return []string{c.Exe} }

func (llamaEngine) Dir(exe string) string { return "" }

func (llamaEngine) Env(base []string) []string { return base }

func (llamaEngine) Parse(line string) *logparse.Event { return nil }

func (llamaEngine) HealthPath() string { return "/health" }

func (llamaEngine) ToolMarker() string  { return "" }
func (llamaEngine) LogsToolCalls() bool { return false }
