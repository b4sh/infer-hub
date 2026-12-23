// Package engine is the inference engines the runner starts (§3.4). The engine follows from the
// model file's extension. ninfer is the first implementation; its code stays in its own packages
// (memopts, launch, logparse) and this package puts it behind the Engine interface.
package engine

import (
	"path/filepath"
	"strings"

	"infer-hub/internal/config"
	"infer-hub/internal/launch"
	"infer-hub/internal/logparse"
	"infer-hub/internal/memopts"
)

// Engine is what the runner needs from one inference engine.
type Engine interface {
	// ModelExt, ScanDir, ApplyDefaults: the model scan and default profiles.
	config.ModelKind

	// Name is the engine id ("ninfer").
	Name() string
	// ExeName is the server executable's file name ("ninfer-serve.exe").
	ExeName() string

	// Family is the model family of a model file (resolved path); "" when unknown.
	Family(modelPath string) string
	// MoE is whether a model file holds a mixture-of-experts model (Stage 39): true, false
	// (dense), nil when the file does not tell or cannot be read.
	MoE(modelPath string) *bool
	// Sampling is the model file's own sampling values by option name (§3.7); nil when it has none.
	Sampling(modelPath string) map[string]float64
	// Catalog is the option catalog for a family (§3.1), for both kinds of model; ModelCatalog is
	// the one of a model.
	Catalog(family string) []memopts.Entry

	// Validate checks a profile's own fields and its options for this engine: only what refuses
	// a save or start (§3.6). Option problems come as *launch.Error.
	Validate(p *config.Profile) error
	// Warnings are option checks that do not stop a save or start (§3.6); options with errors
	// are skipped.
	Warnings(p *config.Profile, modelsDir string) []string
	// LaunchExt is the launch file's extension (".ini").
	LaunchExt() string
	// Build renders the launch file (Launch.Ini is its text); Write also writes it atomically.
	Build(in launch.Input) (*launch.Launch, error)
	Write(in launch.Input, path string) (*launch.Launch, error)
	// Command is the server exe and Python from the settings (Exe "" = not set).
	Command(st config.Settings) Cmd
	// Argv is the command line for a launch file and port (argv[0] = c.Exe).
	Argv(c Cmd) []string
	// Dir is the server's working directory for its exe.
	Dir(exe string) string
	// Env is the server's environment from the runner's (nil = inherit).
	Env(base []string) []string

	// Parse reads one server output line; nil when the line carries nothing.
	Parse(line string) *logparse.Event
	// HealthPath is polled while starting; a 200 whose JSON body has no `"loaded": false` means
	// ready ("" = ready only from the log).
	HealthPath() string
	// ToolMarker starts raw tool-call markup returned as text (the proxy looks for it), for a
	// model family.
	ToolMarker(family string) string
	// ContextKey is the option holding the context size ("max-context"; llama.cpp "ctx-size").
	ContextKey() string
	// UnsetContext is the context the server uses when the profile sets none: own is false when
	// the engine has no rule of its own (the supervisor assumes its default); n 0 = not known
	// before the server logs it (llama.cpp with fit on).
	UnsetContext(p *config.Profile, modelsDir string) (n int, own bool)
	// NormalizeOptions returns a copy of the options under the names a profile stores (§3.6).
	NormalizeOptions(opts map[string]any) map[string]any
	// BareOptions is NormalizeOptions without Basalt's section prefixes: the names the engine
	// reads.
	BareOptions(opts map[string]any) map[string]any
	// TuneInfo is whether the parameter assistant works with a profile, and what it offers;
	// TunePlan is how it runs one (Stage 41). ExtendsContext: the options stretch the context past
	// the training context, which is then no upper bound.
	TuneInfo(p *config.Profile, modelsDir string) TuneInfo
	TunePlan(p *config.Profile, modelsDir string, r TuneRequest) TunePlan
	ExtendsContext(opts map[string]any) bool
	// StepDown: the runner's context step-down may run for these options (llama.cpp: only with
	// fit off, §3.8; Basalt: never).
	StepDown(opts map[string]any) bool
	// LogsToolCalls: the "done" line counts tool calls (ninfer); otherwise the proxy counts
	// them from the responses (Basalt logs `end=stop` for a tool-call answer, §3.4).
	LogsToolCalls() bool
}

// Cmd is what the command line is made of.
type Cmd struct {
	Exe        string
	LaunchPath string
	Port       int
	Python     string   // Basalt's --python ("" = none)
	Args       []string // the launch's argv after the exe (launch.Launch.Args; llama.cpp)
}

// Ninfer is the ninfer engine (ninfer-serve).
var Ninfer Engine = ninfer{}

var all = []Engine{Ninfer, Basalt, Llama}

// All lists the engines.
func All() []Engine { return append([]Engine(nil), all...) }

// ModelKinds are the engines' model kinds, for config.Store.SetModelKinds.
func ModelKinds() []config.ModelKind {
	out := make([]config.ModelKind, len(all))
	for i, e := range all {
		out[i] = e
	}
	return out
}

// ByName returns the engine with that name, or nil.
func ByName(name string) Engine {
	for _, e := range all {
		if e.Name() == name {
			return e
		}
	}
	return nil
}

// ByExt returns the engine whose model files have extension ext (".ninfer"), or nil.
func ByExt(ext string) Engine {
	for _, e := range all {
		if strings.EqualFold(ext, e.ModelExt()) {
			return e
		}
	}
	return nil
}

// ByLaunchExt returns the engine whose launch files have extension ext (".json"), or nil.
func ByLaunchExt(ext string) Engine {
	for _, e := range all {
		if strings.EqualFold(ext, e.LaunchExt()) {
			return e
		}
	}
	return nil
}

// ForModel is the engine of a model file by its extension; ninfer when no engine claims it
// (a profile always ran on ninfer before Stage 21).
func ForModel(model string) Engine {
	if e := ByExt(filepath.Ext(model)); e != nil {
		return e
	}
	return Ninfer
}

// ForProfile is ForModel for a profile's model.
func ForProfile(p *config.Profile) Engine { return ForModel(p.Model) }

// LaunchFiles are the names a profile may have in the launch folder (§3): its launch file for
// its current engine, plus Basalt's counters file.
func LaunchFiles(p *config.Profile) []string {
	e := ForProfile(p)
	out := []string{p.ID + e.LaunchExt()}
	if e == Basalt {
		out = append(out, p.ID+config.TotalsSuffix)
	}
	return out
}

// KeepLaunchFiles is LaunchFiles of every profile, for config.Store.SweepLaunch.
func KeepLaunchFiles(ps []config.Profile) []string {
	var out []string
	for i := range ps {
		out = append(out, LaunchFiles(&ps[i])...)
	}
	return out
}
