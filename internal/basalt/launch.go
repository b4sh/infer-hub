package basalt

import (
	"bytes"
	"encoding/json"
	"fmt"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"

	"infer-hub/internal/config"
	"infer-hub/internal/launch"
	"infer-hub/internal/memopts"
)

// Scopes of a catalog entry: where the option goes in the launch JSON (§3.4).
const (
	ScopeEntry  = "entry"  // models[0], next to "model"
	ScopeEngine = "engine" // the "engine" object
)

// KV lists the kv values per family (the list the engine's error names, §3.4); a family not
// listed gets KVAll.
var KV = map[string][]string{
	"qwen4exp": {"fp16", "int8", "q4_0", "nvfp4", "k8v4", "k8v5"},
	"inkling2": {"fp16", "fp8", "int8", "nvfp4"},
	"gemma4":   {"fp16", "fp8"},
}

// KVAll is the kv list for a family the runner does not know.
var KVAll = []string{"fp16", "fp8", "int8", "q4_0", "nvfp4", "k8v4", "k8v5"}

func fl(v float64) *float64 { return &v }

// Drafters lists the drafter values per family (only qwen4exp has the flag, §3.4).
var Drafters = map[string][]string{"qwen4exp": {"mtp", "dflash2"}}

// Efforts lists the reasoning-effort values per family without aliases (Qwen4: medium = high,
// max = xhigh); a family not listed gets EffortsAll (§3.4, Stage 32).
var Efforts = map[string][]string{"qwen4exp": {"none", "low", "high", "xhigh"}}

// EffortsAll is every value Basalt's --reasoning-effort takes.
var EffortsAll = []string{"none", "low", "medium", "high", "xhigh", "max"}

// catalog is the Basalt option catalog (§3.4, Stage 21.6). Scope follows Basalt's config
// reader: the server's model options (max-running, vision, reasoning-effort) and the per-model engine flags
// (kv, spec, drafter) go in the model entry, where an unknown flag stops the start; the
// generic engine flags go in "engine". Lossy flags (route-prior, route-tail-skip,
// relaxed-drafting) and the flags not checked in 21.1 (suffix-draft, prompt-cache-root) are
// not offered.
var catalog = []memopts.Entry{
	{Key: "max-context", Type: memopts.TypeInt, Min: fl(1), Scope: ScopeEngine, Family: memopts.FamilyAll,
		Default: "8192", Help: "longest context (tokens) one request may use; KV is allocated per request"},
	{Key: "kv", Type: memopts.TypeEnum, Scope: ScopeEntry, Family: memopts.FamilyAll,
		Help: "KV cache format"},
	{Key: "max-running", Type: memopts.TypeInt, Min: fl(1), Max: fl(64), Scope: ScopeEntry, Family: memopts.FamilyAll,
		Default: "1", Help: "requests served at the same time"},
	{Key: "ram-reserve-mib", Type: memopts.TypeInt, Min: fl(0), Scope: ScopeEngine, Family: memopts.FamilyAll,
		Help: "RAM (MiB) Basalt leaves free for other programs; requests stop when free RAM falls below it"},
	{Key: "checkpoint-pool-mib", Type: memopts.TypeInt, Min: fl(0), Scope: ScopeEngine, Family: memopts.FamilyAll,
		Help: "memory (MiB) for prompt-cache checkpoints"},
	{Key: "resident-budget-gib", Type: memopts.TypeFloat, Min: fl(0.001), Scope: ScopeEngine, Family: memopts.FamilyAll,
		Help: "RAM (GiB) pinned for experts that do not fit on the GPU; the rest are read from the model file"},
	{Key: "vram-reserve-mib", Type: memopts.TypeInt, Min: fl(256), Scope: ScopeEngine, Family: memopts.FamilyAll,
		Help: "VRAM (MiB) left free besides the expert cache"},
	{Key: "spec", Type: memopts.TypeInt, Min: fl(0), Scope: ScopeEntry, Family: memopts.FamilyAll,
		Default: "the model's", Help: "drafted tokens per window; 0 = no drafting"},
	{Key: "drafter", Type: memopts.TypeEnum, Scope: ScopeEntry, Family: "qwen4exp",
		Help: "drafter: the model's MTP head or the pack's DFlash 2 drafter"},
	{Key: "vision", Type: memopts.TypeEnum, Values: []string{"dynamic", "off"}, Scope: ScopeEntry, Family: memopts.FamilyAll,
		Default: "off", Help: "image input; dynamic loads the vision tower when an image comes"},
	{Key: "reasoning-effort", Type: memopts.TypeEnum, Lossy: true, Scope: ScopeEntry, Family: memopts.FamilyAll,
		Default: "the model's", Help: "default reasoning effort; a request's own value wins, none = no thinking"},
}

func applies(e *memopts.Entry, family string) bool {
	return e.Family == memopts.FamilyAll || e.Family == family
}

// Catalog is the option catalog for a family: the entries that apply to it, enum values
// resolved for it.
func Catalog(family string) []memopts.Entry {
	out := []memopts.Entry{}
	for _, e := range catalog {
		if !applies(&e, family) {
			continue
		}
		switch e.Key {
		case "kv":
			e.Values = kvValues(family)
		case "reasoning-effort":
			e.Values = effortValues(family)
		case "drafter":
			e.Values = append([]string{}, Drafters[family]...)
		default:
			e.Values = append([]string(nil), e.Values...)
		}
		out = append(out, e)
	}
	return out
}

func kvValues(family string) []string {
	if l, ok := KV[family]; ok {
		return append([]string{}, l...)
	}
	return append([]string{}, KVAll...)
}

func effortValues(family string) []string {
	if l, ok := Efforts[family]; ok {
		return append([]string{}, l...)
	}
	return append([]string{}, EffortsAll...)
}

func entry(key, family string) (memopts.Entry, bool) {
	for _, e := range Catalog(family) {
		if e.Key == key {
			return e, true
		}
	}
	return memopts.Entry{}, false
}

func anyEntry(key string) (memopts.Entry, bool) {
	for _, e := range catalog {
		if e.Key == key {
			return e, true
		}
	}
	return memopts.Entry{}, false
}

var keyRE = regexp.MustCompile(`^[a-z0-9][a-z0-9-]*$`)

// reserved keys and why a profile may not set them.
var reserved = map[string]string{
	"host":   "is set by the launcher (Basalt listens on 127.0.0.1)",
	"port":   "is set by the launcher (settings.serverPort)",
	"model":  "comes from the profile's model field",
	"config": "is set by the launcher",
	"python": "comes from settings.basaltPython",
}

// ValidateOptions checks option names and values for a family: no reserved keys and only
// catalog keys, since Basalt skips unknown engine keys silently (§3.4).
func ValidateOptions(opts map[string]any, family string) []string {
	var probs []string
	keys := make([]string, 0, len(opts))
	for k := range opts {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		if !keyRE.MatchString(k) {
			probs = append(probs, fmt.Sprintf("invalid option name %q", k))
			continue
		}
		if why, ok := reserved[k]; ok {
			probs = append(probs, fmt.Sprintf("option %q %s", k, why))
			continue
		}
		e, ok := entry(k, family)
		if !ok {
			if other, known := anyEntry(k); known {
				probs = append(probs, fmt.Sprintf("%s is only for %s models", k, other.Family))
			} else {
				probs = append(probs, fmt.Sprintf("unknown Basalt option %q", k))
			}
			continue
		}
		if msg := memopts.CheckValue(&e, opts[k], family); msg != "" {
			probs = append(probs, k+" "+msg)
		}
	}
	return probs
}

// Validate checks a profile's own fields and its options (problems as *launch.Error).
func Validate(p *config.Profile, modelsDir string) error {
	if err := p.Validate(); err != nil {
		return err
	}
	if probs := ValidateOptions(p.Options, Family(p.ModelPath(modelsDir))); len(probs) > 0 {
		return &launch.Error{Problems: probs}
	}
	return nil
}

// Build validates the profile (with overrides) and renders the launch JSON: {"version": 2,
// "models": [{"model": <abs path>, <entry options>}], "engine": {<engine options>},
// "server": {"port": in.Port}} (§3.4). Launch.Ini holds the JSON text.
func Build(in launch.Input) (*launch.Launch, error) {
	p := in.Profile
	if err := p.Validate(); err != nil {
		return nil, err
	}
	opts := make(map[string]any, len(p.Options)+len(in.Overrides))
	for k, v := range p.Options {
		opts[k] = v
	}
	for k, v := range in.Overrides {
		if v == nil {
			delete(opts, k)
		} else {
			opts[k] = v
		}
	}
	modelPath := p.ModelPath(in.ModelsDir)
	family := Family(modelPath)
	probs := ValidateOptions(opts, family)
	if !filepath.IsAbs(modelPath) {
		probs = append(probs, "model path is not absolute (models directory not set?): "+modelPath)
	}
	if in.Port < 1 || in.Port > 65535 {
		probs = append(probs, "server port must be 1..65535, got "+strconv.Itoa(in.Port))
	}
	if len(probs) > 0 {
		return nil, &launch.Error{Problems: probs}
	}
	model := map[string]any{"model": modelPath}
	eng := map[string]any{}
	for k, v := range opts {
		e, _ := entry(k, family)
		if e.Scope == ScopeEntry {
			model[k] = v
		} else {
			eng[k] = v
		}
	}
	doc := struct {
		Version int              `json:"version"`
		Models  []map[string]any `json:"models"`
		Engine  map[string]any   `json:"engine"`
		Server  struct {
			Port int `json:"port"`
		} `json:"server"`
	}{Version: 2, Models: []map[string]any{model}, Engine: eng}
	doc.Server.Port = in.Port
	var b bytes.Buffer
	enc := json.NewEncoder(&b)
	enc.SetEscapeHTML(false)
	enc.SetIndent("", "  ")
	if err := enc.Encode(doc); err != nil {
		return nil, &launch.Error{Problems: []string{"cannot render launch JSON: " + strings.TrimSpace(err.Error())}}
	}
	return &launch.Launch{Ini: b.String(), ModelPath: modelPath, Options: opts}, nil
}

// Write builds the launch JSON and writes it atomically to path.
func Write(in launch.Input, path string) (*launch.Launch, error) {
	l, err := Build(in)
	if err != nil {
		return nil, err
	}
	if err := config.WriteFileAtomic(path, []byte(l.Ini)); err != nil {
		return nil, err
	}
	return l, nil
}

// Argv is `basalt.exe serve --config <json> [--python <abs python>]`; the port is in the JSON
// (server.port), so there is no --port (§3.4).
func Argv(exe, jsonPath, python string) []string {
	argv := []string{exe, "serve", "--config", jsonPath}
	if python != "" {
		argv = append(argv, "--python", python)
	}
	return argv
}

// Dir is the working directory: the Basalt top directory (bin\..).
func Dir(exe string) string { return config.BasaltTop(exe) }
