package basalt

import (
	"bytes"
	"encoding/json"
	"fmt"
	"path/filepath"
	"slices"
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
	ScopeServer = "server" // the "server" object; only by the prefix `server.` (§3.6)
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
		Default: "4096", Help: "RAM (MiB) for prompt-cache checkpoints, taken at the start"},
	{Key: "resident-budget-gib", Needs: memopts.NeedsMoE, Type: memopts.TypeFloat, Min: fl(0.001), Scope: ScopeEngine, Family: memopts.FamilyAll,
		Help: "RAM (GiB) pinned for experts that do not fit on the GPU; the rest are read from the model file"},
	{Key: "vram-reserve-mib", Type: memopts.TypeInt, Min: fl(256), Scope: ScopeEngine, Family: memopts.FamilyAll,
		Help:      "VRAM (MiB) left free (on a MoE model besides the expert cache)",
		HelpMoE:   "VRAM (MiB) left free besides the expert cache",
		HelpDense: "VRAM (MiB) left free"},
	{Key: "spec", Type: memopts.TypeInt, Min: fl(0), Scope: ScopeEntry, Family: memopts.FamilyAll,
		Default: "the model's", Help: "drafted tokens per window; 0 = no drafting"},
	{Key: "drafter", Type: memopts.TypeEnum, Scope: ScopeEntry, Family: "qwen4exp",
		Help: "drafter: the model's MTP head or the pack's DFlash 2 drafter"},
	{Key: "vision", Type: memopts.TypeEnum, Values: []string{"dynamic", "off"}, Scope: ScopeEntry, Family: memopts.FamilyAll,
		Default: "off", Help: "image input; dynamic loads the vision tower when an image comes"},
	{Key: "reasoning-effort", Type: memopts.TypeEnum, Lossy: true, Scope: ScopeEntry, Family: memopts.FamilyAll,
		Default: "the model's", Help: "default reasoning effort; a request's own value wins, none = no thinking"},
	// Stage 40: measured in 40.1 (§8). The families are those of Basalt's
	// data/flags.toml (0.10.0).
	{Key: "kv-resident", Type: memopts.TypeInt, Min: fl(0), Scope: ScopeEntry, Family: "qwen4exp", Families: []string{"qwen35", "qwen35moe"},
		Default: "0 (off)", Help: "tokens of the KV cache kept in VRAM, the rest in pinned RAM (Qwen4: at least 20480); 0 = all in VRAM"},
	{Key: "ple-io", Needs: memopts.NeedsMoE, Type: memopts.TypeEnum, Values: []string{"direct", "ram"}, Scope: ScopeEntry,
		Family: "qwen4exp", Families: []string{"deepseek41", "hy4flash"},
		Default: "direct", Help: "n-gram table: read from the SSD as needed (direct) or held in RAM (ram)"},
	{Key: "conversation-cache-mib", Type: memopts.TypeInt, Min: fl(0), Scope: ScopeEntry, Family: memopts.FamilyAll,
		Default: "0 (off)", Help: "RAM (MiB) for conversations that leave VRAM, so going back to one is fast"},
	{Key: "conversation-cache-disk-mib", Type: memopts.TypeInt, Min: fl(0), Scope: ScopeEntry, Family: memopts.FamilyAll,
		Default: "0 (off)", Help: "SSD space (MiB) for conversations of 8192 tokens or more; they survive a restart"},
	// Stage 34: sampling defaults (§3.7); the ranges are Basalt's SAMPLING_KEYS (serve/config.py).
	{Key: "temperature", Type: memopts.TypeFloat, Min: fl(0), Scope: ScopeEntry, Family: memopts.FamilyAll,
		Default: "0", Help: "randomness; 0 = always the most likely token"},
	{Key: "top-p", Type: memopts.TypeFloat, Min: fl(0), ExclMin: true, Max: fl(1), Scope: ScopeEntry, Family: memopts.FamilyAll,
		Default: "off", Help: "keep the most likely tokens up to this total probability; 1 = off"},
	{Key: "top-k", Type: memopts.TypeInt, Min: fl(-1), Scope: ScopeEntry, Family: memopts.FamilyAll,
		Default: "off", Help: "keep this many most likely tokens; 0 or -1 = off"},
	{Key: "min-p", Type: memopts.TypeFloat, Min: fl(0), Max: fl(1), Scope: ScopeEntry, Family: memopts.FamilyAll,
		Default: "off", Help: "drop tokens below this share of the best token's probability; 0 = off"},
	{Key: "presence-penalty", Type: memopts.TypeFloat, Scope: ScopeEntry, Family: memopts.FamilyAll,
		Default: "off", Help: "penalty for tokens already used; 0 = off"},
	{Key: "frequency-penalty", Type: memopts.TypeFloat, Scope: ScopeEntry, Family: memopts.FamilyAll,
		Default: "off", Help: "penalty growing with each use of a token; 0 = off"},
	{Key: "repetition-penalty", Type: memopts.TypeFloat, Min: fl(0), ExclMin: true, Scope: ScopeEntry, Family: memopts.FamilyAll,
		Default: "off", Help: "makes tokens of the last penalty-last-n less likely; 1 = off"},
	{Key: "penalty-last-n", Type: memopts.TypeInt, Min: fl(0), Max: fl(4096), Scope: ScopeEntry, Family: memopts.FamilyAll,
		Default: "64", Help: "tokens repetition-penalty looks back on"},
	{Key: "seed", Type: memopts.TypeInt, Scope: ScopeEntry, Family: memopts.FamilyAll,
		Default: "random", Help: "same seed and request = same reply"},
}

// layout is the editor's fields (§3.4, §5.1); max-context is a basic field.
var layout = []memopts.Place{
	{Section: memopts.SectionServer, Group: memopts.GroupWeights, Keys: []string{"resident-budget-gib", "ple-io"}},
	{Section: memopts.SectionServer, Group: memopts.GroupKV, Keys: []string{"kv", "kv-resident", "max-running"}},
	{Section: memopts.SectionServer, Group: memopts.GroupDrafter, Keys: []string{"spec", "drafter"}},
	{Section: memopts.SectionServer, Group: memopts.GroupImages, Keys: []string{"vision"}},
	{Section: memopts.SectionServer, Group: memopts.GroupReserves, Keys: []string{"vram-reserve-mib", "ram-reserve-mib",
		"checkpoint-pool-mib", "conversation-cache-mib", "conversation-cache-disk-mib"}},
	{Section: memopts.SectionBehavior, Keys: []string{"reasoning-effort"}},
	{Section: memopts.SectionSampling, Keys: []string{"temperature", "top-p", "top-k", "min-p", "presence-penalty",
		"frequency-penalty", "repetition-penalty", "penalty-last-n", "seed"}},
}

func applies(e *memopts.Entry, family string) bool {
	return e.Family == memopts.FamilyAll || e.Family == family || (family != "" && slices.Contains(e.Families, family))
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
	return memopts.Arrange(out, layout)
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

// entry is a catalog option as it is for a family; anyEntry whatever the family.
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
			if key == "drafter" {
				for _, l := range Drafters {
					e.Values = append(e.Values, l...)
				}
				slices.Sort(e.Values)
				e.Values = slices.Compact(e.Values)
			}
			return e, true
		}
	}
	return memopts.Entry{}, false
}

// reserved keys and why a profile may not set them.
var reserved = map[string]string{
	"host":   "is set by the launcher (Basalt listens on 127.0.0.1)",
	"port":   "is set by the launcher (settings.serverPort)",
	"model":  "comes from the profile's model field",
	"config": "is set by the launcher",
	"python": "comes from settings.basaltPython",
}

// split takes a normalized key apart: the section its prefix names ("" without one) and the
// option's bare name.
func split(key string) (section, name string) {
	for _, s := range []string{ScopeEngine, ScopeServer, ScopeEntry} {
		if rest, ok := strings.CutPrefix(key, s+"."); ok {
			return s, launch.NormalizeName(rest)
		}
	}
	return "", key
}

// SectionOf is where an option goes in the launch JSON: its prefix, else the catalog's scope, else
// the model entry, where a flag the model does not have stops the start (§3.6).
func SectionOf(key string) string {
	s, name := split(key)
	if s != "" {
		return s
	}
	if e, ok := anyEntry(name); ok {
		return e.Scope
	}
	return ScopeEntry
}

// key is Rules.Key: the prefix stays in the stored name, except one that names the section the
// catalog has for the option anyway, so the runner finds `engine.max-context` as max-context.
func key(raw string) (string, string) {
	s, name := split(launch.NormalizeName(raw))
	if s == "" {
		return name, name
	}
	if e, ok := anyEntry(name); ok && e.Scope == s {
		return name, name
	}
	return s + "." + name, name
}

var rules = launch.Rules{Key: key, Value: launch.CheckValue,
	Reserved: func(name string) (string, bool) { why, ok := reserved[name]; return why, ok }}

// NormalizeKeys returns opts under the names the profile stores (§3.6).
func NormalizeKeys(opts map[string]any) map[string]any { return rules.Normalize(opts) }

// BareName is an option's name without its section prefix.
func BareName(key string) string {
	_, name := split(key)
	return name
}

// BareNames is opts without section prefixes: what the engine gets, whatever the section.
func BareNames(opts map[string]any) map[string]any {
	out := make(map[string]any, len(opts))
	for k, v := range NormalizeKeys(opts) {
		_, name := split(k)
		out[name] = v
	}
	return out
}

// Warnings are the option checks that do not stop a save or start (§3.6): an option outside the
// catalog or of another family, a value outside the catalog's list or range, a catalog option
// under "server", where Basalt refuses it. A catalog option moved between "engine" and the model
// entry gets none: Basalt takes it from both (§3.4). Options with errors (Validate) are skipped.
func Warnings(opts map[string]any, family string) []string {
	opts, _ = rules.Check(opts)
	keys := make([]string, 0, len(opts))
	for k := range opts {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	var out []string
	for _, k := range keys {
		_, name := split(k)
		e, ok := entry(name, family)
		if !ok && family == "" {
			e, ok = anyEntry(name) // the model file could not be read: no guess about its family
		}
		if !ok {
			if other, known := anyEntry(name); known {
				out = append(out, fmt.Sprintf("%s is only for %s models", k, strings.Join(append([]string{other.Family}, other.Families...), " or ")))
				continue
			}
			where := "written to the model entry"
			switch SectionOf(k) {
			case ScopeEngine:
				where = `written to "engine", where Basalt skips a flag the model does not have`
			case ScopeServer:
				where = `written to "server"`
			}
			out = append(out, fmt.Sprintf("unknown Basalt option %q: %s", name, where))
			continue
		}
		if SectionOf(k) == ScopeServer {
			out = append(out, fmt.Sprintf(`%s is not a server option: Basalt refuses it in "server"; use %s`, name, name))
		}
		if msg := memopts.CheckValue(&e, opts[k], family); msg != "" {
			out = append(out, k+" "+msg)
		}
	}
	return out
}

// Validate checks a profile's own fields and its options: only what the launch file cannot hold
// is an error (§3.6; problems as *launch.Error).
func Validate(p *config.Profile) error {
	if err := p.Validate(); err != nil {
		return err
	}
	if _, probs := rules.Check(p.Options); len(probs) > 0 {
		return &launch.Error{Problems: probs}
	}
	return nil
}

// Build validates the profile (with overrides) and renders the launch JSON: {"version": 2,
// "models": [{"model": <abs path>, <entry options>}], "engine": {<engine options>},
// "server": {<server. options>, "port": in.Port}} (§3.4, §3.6). Launch.Ini holds the JSON text.
func Build(in launch.Input) (*launch.Launch, error) {
	p := in.Profile
	if err := p.Validate(); err != nil {
		return nil, err
	}
	opts, probs := rules.Check(rules.Merge(p.Options, in.Overrides))
	modelPath := p.ModelPath(in.ModelsDir)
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
	srv := map[string]any{"port": in.Port}
	sections := map[string]map[string]any{ScopeEntry: model, ScopeEngine: eng, ScopeServer: srv}
	for k, v := range opts {
		_, name := split(k)
		sections[SectionOf(k)][name] = v
	}
	doc := struct {
		Version int              `json:"version"`
		Models  []map[string]any `json:"models"`
		Engine  map[string]any   `json:"engine"`
		Server  map[string]any   `json:"server"`
	}{Version: 2, Models: []map[string]any{model}, Engine: eng, Server: srv}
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
