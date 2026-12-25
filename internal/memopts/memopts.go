// Package memopts is the catalog of ninfer options that trade VRAM for context (SPEC §3.1):
// typed entries for the profile editor, model-family detection and validation.
// Options outside the catalog are not checked here.
package memopts

import (
	"encoding/json"
	"fmt"
	"maps"
	"math"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"
)

// Families. FamilyAll on an entry means every model; a model of no known family has FamilyNone.
const (
	FamilyAll        = "all"
	FamilyNone       = ""
	FamilyInkling2   = "inkling2"
	FamilyQwen35Core = "qwen35core"
	FamilyFlashNext  = "flashnext" // Qwen4 and Qwen3.8-Flash-Next (Stage 20)
	// Muse Glimmer (Stage 42; options and values: §8, Stage 42.1)
	FamilyMuseGlimmer = "museglimmer"
)

// Types of entries.
const (
	TypeEnum  = "enum"
	TypeInt   = "int"
	TypeFloat = "float"
	TypeBool  = "bool"
	TypePath  = "path" // a file path, relative to the models dir (Stage 20)
	TypeText  = "text" // free text (Stage 40)
)

// Entry is one catalog option.
type Entry struct {
	Key    string   `json:"key"`
	Type   string   `json:"type"`
	Values []string `json:"values,omitempty"` // enum values (for the requested family)
	Min    *float64 `json:"min,omitempty"`
	Max    *float64 `json:"max,omitempty"`
	// ExclMin: Min itself is not allowed (Basalt's top-p, Stage 34).
	ExclMin bool   `json:"exclMin,omitempty"`
	Family  string `json:"family"` // FamilyAll or one family
	// Families: more families the entry applies to besides Family (Stage 20).
	Families []string `json:"families,omitempty"`
	// Lossy: the output changes. LosslessValues are enum values that do not change it.
	Lossy          bool     `json:"lossy"`
	LosslessValues []string `json:"losslessValues,omitempty"`
	Excludes       []string `json:"excludes,omitempty"` // keys that may not be set together
	// Requires: the option is valid only when another option has this value (Stage 18).
	Requires *Requirement `json:"requires,omitempty"`
	// Auto: an int entry that also takes the string "auto" (Stage 18).
	Auto bool `json:"auto,omitempty"`
	// Words: more strings an int entry takes besides auto (Stage 20, kv-resident's "all").
	Words   []string `json:"words,omitempty"`
	Default string   `json:"default,omitempty"` // ninfer's default, for display
	Help    string   `json:"help"`
	// Scope: where a Basalt option goes in the launch JSON, "entry" (models[0]) or "engine"
	// (§3.4, Stage 21.5); empty for ninfer.
	Scope string `json:"scope,omitempty"`

	// Needs: only a MoE or only a dense model can use the option (Stage 40).
	Needs string `json:"needs,omitempty"`
	// Section and Group: where the editor shows the field; no section = a Custom options row.
	Section string `json:"section,omitempty"`
	Group   string `json:"group,omitempty"`
	// HelpMoE, HelpDense: the help text for a model of a known kind (ForKind); empty = Help.
	HelpMoE   string `json:"-"`
	HelpDense string `json:"-"`

	elsewhere    bool                // checked by the launch package, not here
	familyValues map[string][]string // enum values of a family, replacing Values (§8, Stage 10.1)
	// a family's own LosslessValues and Default, and the families that do not take Auto (Stage 42)
	familyLossless map[string][]string
	familyDefault  map[string]string
	noAuto         []string
}

// Requirement: another option must have one of these values.
type Requirement struct {
	Key    string   `json:"key"`
	Values []string `json:"values"`
	// AllowUnset: the requirement is also met when the other option is not set (Stage 20).
	AllowUnset bool `json:"allowUnset,omitempty"`
}

func f(v float64) *float64 { return &v }

// Families and enum values follow the real-server check (§8, Stage 10.1). A model of no known
// family gets the generic lists (unchecked).
var catalog = []Entry{
	{Key: "kv-headroom-mib", Type: TypeInt, Min: f(0), Family: FamilyAll, Default: "1024",
		Help: "VRAM (MiB) left free when ninfer sizes the KV cache; higher = less VRAM used, less KV (no effect with kv-capacity set)"},
	{Key: "kv-dtype", Type: TypeEnum, Family: FamilyAll, Lossy: true, LosslessValues: []string{"bf16", "mxfp8"},
		Values: []string{"bf16", "int8", "fp8", "rk8v4", "rk4v4", "rk4v4-e8", "rk2v4-e8", "nvfp4", "k8v4", "bf16p"},
		familyValues: map[string][]string{
			FamilyInkling2:    inklingKV,
			FamilyQwen35Core:  {"bf16", "int8", "fp8", "rk8v4", "rk4v4", "rk4v4-e8", "rk2v4-e8", "nvfp4", "k8v4", "bf16p"},
			FamilyFlashNext:   {"bf16", "fp16", "int8", "fp8", "rk8v4", "rk4v4", "rk4v4-e8", "rk2v4-e8", "nvfp4", "k8v4", "bf16p"},
			FamilyMuseGlimmer: {"bf16", "fp16", "int8", "fp8", "mxfp8", "rk8v4", "rk4v4", "rk4v4-e8", "rk2v4-e8", "nvfp4", "k8v4"},
		},
		familyLossless: map[string][]string{FamilyMuseGlimmer: {"bf16", "fp16"}},
		Default:        "bf16 (Inkling 2: mxfp8)", familyDefault: map[string]string{FamilyMuseGlimmer: "bf16, stored as fp16"},
		Help: "KV cache storage type; smaller types fit more context but change the output"},
	{Key: "lm-head-q6", Type: TypeBool, Family: FamilyInkling2, Lossy: true, Excludes: []string{"lm-head-q4"},
		Help: "store the output head as Q6 (+0.01% perplexity); needs a Q8_G32 head in the artifact"},
	{Key: "lm-head-q4", Type: TypeBool, Family: FamilyInkling2, Lossy: true, Excludes: []string{"lm-head-q6"},
		Help: "store the output head as Q4 (+0.69% perplexity); needs a Q8_G32 head in the artifact"},
	{Key: "embedding-q6", Type: TypeBool, Family: FamilyInkling2, Lossy: true, Excludes: []string{"embedding-q4"},
		Help: "store the token embedding as Q6; needs a Q8_G32 embedding in the artifact"},
	{Key: "embedding-q4", Type: TypeBool, Family: FamilyInkling2, Lossy: true, Excludes: []string{"embedding-q6"},
		Help: "store the token embedding as Q4; needs a Q8_G32 embedding in the artifact"},
	{Key: "embedding-residency", Type: TypeEnum, Family: FamilyAll, Values: []string{"auto", "device", "host"},
		familyValues: map[string][]string{FamilyInkling2: {"auto", "device"}, FamilyFlashNext: {"auto", "device"}}, Default: "auto",
		Help: "token embedding on the GPU (device) or read in place from pinned RAM (host: ~0.3 GiB less VRAM on Qwen3.8 27B, ~2.5 GiB on Muse Glimmer 30B)"},
	{Key: "cuda-graph", Type: TypeBool, Family: FamilyAll, Default: "on",
		Help: "false = decode without CUDA Graphs (--no-cuda-graph): frees the graph allowance, slower decode"},
	{Key: "cuda-graph-allowance-mib", Type: TypeInt, Min: f(0), Family: FamilyAll, Default: "0 (computed)",
		Help: "CUDA Graph driver-state allowance (MiB) taken from the KV sizing budget"},
	{Key: "wddm-evictable-budget", Type: TypeBool, Family: FamilyAll,
		Help: "Windows: budget against dedicated memory, committing arenas at startup (more KV, almost no VRAM left free)"},
	{Key: "rope-yarn", Type: TypeBool, Family: FamilyQwen35Core, Families: []string{FamilyFlashNext}, Lossy: true, Excludes: []string{"rope-scaling-factor"},
		Help: "past the native window apply YaRN at factor max-context / native"},
	{Key: "rope-yarn-factor", Type: TypeFloat, Min: f(1), Max: f(4), Family: FamilyQwen35Core, Families: []string{FamilyFlashNext}, Lossy: true, Default: "1",
		Excludes: []string{"rope-scaling-factor"},
		Help:     "apply YaRN at this fixed factor (1..4) to every position"},
	{Key: "rope-scaling-factor", Type: TypeFloat, Min: f(1), Max: f(32), Family: FamilyQwen35Core, Families: []string{FamilyFlashNext}, Lossy: true, Default: "1 (off)",
		Excludes: []string{"rope-yarn", "rope-yarn-factor"},
		Help:     "instead of YaRN, interpolate positions past the native window linearly (1..32)"},
	{Key: "loop-kv", Type: TypeEnum, Family: FamilyInkling2, Values: []string{"per-pass", "last-full", "last-all"},
		Lossy: true, LosslessValues: []string{"per-pass"}, Default: "per-pass",
		Help: "KV of the looped core: last-full halves the context-growing KV, last-all also the windowed rings"},
	// Stage 18: the other VRAM-saving options of the profile editor (§3.1).
	{Key: "expert-residency", Needs: NeedsMoE, Type: TypeEnum, Family: FamilyAll, Values: []string{"device", "host", "disk"}, Default: "device",
		Help: "Where MoE experts live: GPU, pinned host RAM (the GPU caches the most used) or read from the model file"},
	{Key: "expert-host-mib", Needs: NeedsMoE, Type: TypeInt, Min: f(0), Family: FamilyAll, Default: "as many as fit",
		Requires: &Requirement{Key: "expert-residency", Values: []string{"host"}},
		Help:     "Host experts: pin at most this many MiB in RAM; the rest are read from the model file"},
	{Key: "expert-route-bias", Needs: NeedsMoE, Type: TypeFloat, Min: f(0), Max: f(1), Family: FamilyAll, Lossy: true, LosslessValues: []string{"0"}, Default: "0",
		Requires: &Requirement{Key: "expert-residency", Values: []string{"host", "disk"}},
		Help:     "Prefer experts the GPU already holds; faster decode, answers vary between runs"},
	{Key: "host-cache-mib", Type: TypeInt, Min: f(0), Auto: true, Family: FamilyAll, Default: "8192",
		Help: "Pinned host RAM for conversation snapshots; 0 keeps the cache on the GPU, auto = free RAM"},
	{Key: "default-reasoning-effort", Type: TypeEnum, Family: FamilyAll, Lossy: true,
		Values: []string{"none", "minimal", "low", "medium", "high", "xhigh", "max"},
		Help:   "Reasoning effort for requests that set none"},
	{Key: "reasoning-loop", Type: TypeEnum, Family: FamilyAll, Lossy: true, LosslessValues: []string{"off"},
		Values: []string{"off", "stop", "conclude"}, Default: "off",
		Help: "When thinking repeats itself: stop the reply, or conclude and let the model answer"},
	{Key: "gdn-state-fp16", Type: TypeBool, Family: FamilyQwen35Core, Families: []string{FamilyFlashNext},
		Help: "keep the GDN recurrent state in FP16 (halves each host state image)"},
	// Stage 20: Qwen4 / Flash-Next and drafting (§3.1, §8 Stage 20.1).
	{Key: "ngram-table", Type: TypePath, Family: FamilyFlashNext,
		Help: "N-gram table file the model was published without (required by such models)"},
	{Key: "ngram-residency", Type: TypeEnum, Family: FamilyFlashNext, Values: []string{"disk", "ram"}, Default: "disk",
		Help: "N-gram table rows read from its file as needed (disk) or all loaded into RAM (ram)"},
	{Key: "ngram-ram-mib", Type: TypeInt, Min: f(0), Family: FamilyFlashNext, Default: "0 (off)",
		Requires: &Requirement{Key: "ngram-residency", Values: []string{"disk"}, AllowUnset: true},
		Help:     "RAM (MiB) caching n-gram table rows read from the file"},
	{Key: "kv-resident", Type: TypeInt, Min: f(0), Auto: true, Words: []string{"all"}, Family: FamilyFlashNext,
		Default: "auto (32768 with host / disk experts)",
		Help:    "Sparse-attention KV positions kept on the GPU; the rest stays in pinned RAM (all = every position)"},
	{Key: "expert-cache-mib", Needs: NeedsMoE, Type: TypeInt, Min: f(0), Auto: true, Family: FamilyAll, Default: "auto",
		Help: "GPU cache (MiB) for MoE experts that live in host RAM or the model file"},
	// Stage 40: options that were fixed fields of the page or Custom options; the launch package
	// checks their values.
	{Key: "max-concurrency", Type: TypeInt, Min: f(1), Max: f(64), Auto: true, noAuto: []string{FamilyMuseGlimmer}, Family: FamilyAll, Default: "1", elsewhere: true,
		Help: "requests answered at the same time; each takes VRAM for its state and shares the KV cache"},
	{Key: "spec", Type: TypeEnum, Values: []string{"none", "mtp", "dflash", "dflash2", "dspark", "dspine"}, Family: FamilyAll,
		familyValues: map[string][]string{FamilyMuseGlimmer: {"none", "dflash2"}},
		Default:      "ninfer's", elsewhere: true, Help: "speculative decoding; On above picks the model's usual drafter"},
	{Key: "vision-residency", Type: TypeEnum, Values: []string{"cpu", "overlay", "resident"}, Family: FamilyAll,
		familyValues: map[string][]string{FamilyFlashNext: {"resident"}, FamilyMuseGlimmer: {"overlay", "resident"}},
		Default:      "cpu", familyDefault: map[string]string{FamilyMuseGlimmer: "auto: resident when it fits"}, elsewhere: true,
		Help: "where the vision tower runs: on the CPU, on the GPU only while it reads an image (overlay), or always on the GPU (resident)"},
	{Key: "model-id", Type: TypeText, Family: FamilyAll, Default: "the model's", elsewhere: true,
		Help: "name clients use in API calls"},
	// draft-tokens without spec is rejected (except with --lookup-ngram, which is out of scope).
	{Key: "draft-tokens", Type: TypeInt, Min: f(1), Max: f(15), Family: FamilyAll,
		Requires: &Requirement{Key: "spec", Values: []string{"mtp", "dflash", "dflash2", "dspark", "dspine"}},
		Help:     "Drafted tokens verified per round"},
	// Stage 34: sampling defaults (§3.7), a section of their own in the editor.
	{Key: "temperature", Type: TypeFloat, Min: f(0), Family: FamilyAll, Default: "ninfer's",
		Help: "Randomness; 0 = always the most likely token"},
	{Key: "top-p", Type: TypeFloat, Min: f(0), Max: f(1), Family: FamilyAll, Default: "ninfer's",
		Help: "Keep the most likely tokens up to this total probability; 1 = off"},
	{Key: "top-k", Type: TypeInt, Min: f(0), Max: f(64), Family: FamilyAll, Default: "ninfer's",
		Help: "Keep this many most likely tokens"},
	{Key: "min-p", Type: TypeFloat, Min: f(0), Max: f(1), Family: FamilyAll, Default: "ninfer's",
		Help: "Drop tokens below this share of the best token's probability; 0 = off"},
	{Key: "presence-penalty", Type: TypeFloat, Family: FamilyAll, Default: "ninfer's",
		Help: "Penalty for tokens already used; 0 = off"},
	{Key: "frequency-penalty", Type: TypeFloat, Family: FamilyAll, Default: "ninfer's",
		Help: "Penalty growing with each use of a token; 0 = off"},
	{Key: "seed", Type: TypeInt, Family: FamilyAll, Default: "random",
		Help: "Same seed and request = same reply"},
}

// layout is the editor's fields (§3.1, §5.1). The other entries (lm-head-*, rope-*, loop-kv, …) are
// Custom options.
var layout = []Place{
	{SectionServer, GroupWeights, []string{"expert-residency", "expert-host-mib", "expert-cache-mib", "embedding-residency",
		"ngram-table", "ngram-residency", "ngram-ram-mib"}},
	{SectionServer, GroupKV, []string{"kv-dtype", "kv-resident", "kv-headroom-mib", "max-concurrency"}},
	{SectionServer, GroupDrafter, []string{"spec", "draft-tokens"}},
	{SectionServer, GroupImages, []string{"vision-residency"}},
	{SectionServer, GroupReserves, []string{"host-cache-mib", "cuda-graph"}},
	{SectionBehavior, "", []string{"model-id", "default-reasoning-effort", "reasoning-loop", "expert-route-bias"}},
	{SectionSampling, "", []string{"temperature", "top-p", "top-k", "min-p", "presence-penalty", "frequency-penalty", "seed"}},
}

// inklingKV are the KV types the real server accepts for Inkling 2.
var inklingKV = []string{"mxfp8", "bf16", "fp16", "int8", "rk8v4", "rk4v4"}

var byKey = func() map[string]*Entry {
	m := map[string]*Entry{}
	for i := range catalog {
		m[catalog[i].Key] = &catalog[i]
	}
	return m
}()

// Family detects the model family of a model file: from its manifest when model is a readable
// .ninfer file of a known type, else from the file name (§3.1, Stage 19). Pass the resolved path.
func Family(model string) string {
	if fam, ok := manifestFamily(model); ok {
		return fam
	}
	return familyFromName(model)
}

func familyFromName(model string) string {
	n := strings.ToLower(filepath.Base(strings.ReplaceAll(model, "\\", "/")))
	switch {
	case strings.Contains(n, "inkling-2") || strings.Contains(n, "inkling2"):
		return FamilyInkling2
	case strings.Contains(n, "qwen4") || strings.Contains(n, "flash-next"):
		return FamilyFlashNext
	case strings.Contains(n, "muse-glimmer"):
		return FamilyMuseGlimmer
	case strings.Contains(n, "qwen3.5") || strings.Contains(n, "qwen3.6") || strings.Contains(n, "qwen3.8"):
		return FamilyQwen35Core
	}
	return FamilyNone
}

func applies(e *Entry, family string) bool {
	return e.Family == FamilyAll || e.Family == family || (family != FamilyNone && contains(e.Families, family))
}

// wrongFamily: the entry is for other families than the model's. Not known (FamilyNone) is not wrong.
func wrongFamily(e *Entry, family string) bool { return family != FamilyNone && !applies(e, family) }

// accepted are the enum values a check takes: the family's, or every family's when it is not known.
func (e *Entry) accepted(family string) []string {
	out := e.values(family)
	if family == FamilyNone {
		for _, fam := range slices.Sorted(maps.Keys(e.familyValues)) {
			for _, v := range e.familyValues[fam] {
				if !contains(out, v) {
					out = append(out, v)
				}
			}
		}
	}
	return out
}

func (e *Entry) values(family string) []string {
	if v, ok := e.familyValues[family]; ok {
		return append([]string{}, v...)
	}
	return append([]string{}, e.Values...)
}

// For returns the entries that apply to a family, with enum values resolved for it.
func For(family string) []Entry {
	out := []Entry{}
	for i := range catalog {
		e := catalog[i]
		if !applies(&e, family) {
			continue
		}
		e.Values = e.values(family)
		if l, ok := e.familyLossless[family]; ok {
			e.LosslessValues = append([]string{}, l...)
		}
		if d, ok := e.familyDefault[family]; ok {
			e.Default = d
		}
		e.Auto = e.Auto && !contains(e.noAuto, family)
		out = append(out, e)
	}
	out = Arrange(out, layout)
	for i := range out {
		// without "host" the option has nothing to choose on Windows: auto is device (§8, Stage 40.1)
		if out[i].Key == "embedding-residency" && !contains(out[i].Values, "host") {
			out[i].Section, out[i].Group = "", ""
		}
	}
	return out
}

// Get returns a catalog entry.
func Get(key string) (Entry, bool) {
	e, ok := byKey[key]
	if !ok {
		return Entry{}, false
	}
	return *e, true
}

func number(v any) (float64, bool) {
	switch x := v.(type) {
	case int:
		return float64(x), true
	case int64:
		return float64(x), true
	case float64:
		return x, !math.IsNaN(x) && !math.IsInf(x, 0)
	case json.Number:
		n, err := x.Float64()
		return n, err == nil
	}
	return 0, false
}

func fmtNum(x float64) string { return strconv.FormatFloat(x, 'f', -1, 64) }

// set reports whether an option is "on" for the exclusion rules: a bool true, or any other value.
func set(opts map[string]any, k string) bool {
	v, ok := opts[k]
	if !ok {
		return false
	}
	if b, isBool := v.(bool); isBool {
		return b
	}
	return true
}

func familyName(f string) string {
	switch f {
	case FamilyInkling2:
		return "Inkling 2"
	case FamilyQwen35Core:
		return "Qwen3.5-core (Qwen3.5/3.6/3.8)"
	case FamilyFlashNext:
		return "Qwen4 / Flash-Next"
	case FamilyMuseGlimmer:
		return "Muse Glimmer"
	}
	return f
}

func familyNames(e *Entry) string {
	names := []string{familyName(e.Family)}
	for _, f := range e.Families {
		names = append(names, familyName(f))
	}
	return strings.Join(names, " or ")
}

// Validate checks the catalog options in opts for a model family; other keys are ignored. With an
// unknown family (FamilyNone) no option is reported as another family's.
func Validate(opts map[string]any, family string) []string {
	var probs []string
	keys := make([]string, 0, len(opts))
	for k := range opts {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		e, ok := byKey[k]
		if !ok {
			continue
		}
		if wrongFamily(e, family) {
			probs = append(probs, fmt.Sprintf("%s is only for %s models", k, familyNames(e)))
			continue
		}
		if e.elsewhere {
			if msg := familyRefuses(e, opts[k], family); msg != "" {
				probs = append(probs, k+" "+msg)
			}
			continue
		}
		if msg := checkValue(e, opts[k], family); msg != "" {
			probs = append(probs, k+" "+msg)
		}
	}
	for _, k := range keys {
		e, ok := byKey[k]
		if !ok || e.Requires == nil || wrongFamily(e, family) {
			continue
		}
		v, isSet := opts[e.Requires.Key]
		if (isSet || !e.Requires.AllowUnset) && !contains(e.Requires.Values, fmt.Sprint(v)) {
			probs = append(probs, fmt.Sprintf("%s needs %s = %s", k, e.Requires.Key, strings.Join(e.Requires.Values, " or ")))
		}
	}
	for _, k := range keys {
		e, ok := byKey[k]
		if !ok || !set(opts, k) {
			continue
		}
		for _, x := range keys { // each pair once (k < x)
			if x <= k || !set(opts, x) {
				continue
			}
			if ex, ok := byKey[x]; ok && (contains(e.Excludes, x) || contains(ex.Excludes, k)) {
				probs = append(probs, fmt.Sprintf("%s and %s cannot be used together", k, x))
			}
		}
	}
	return probs
}

// familyRefuses is why a family does not take the value of an elsewhere entry ("" = it does, or the
// value is wrong for every family, which the launch package reports).
func familyRefuses(e *Entry, v any, family string) string {
	s, ok := v.(string)
	if !ok {
		return ""
	}
	if s == "auto" && contains(e.noAuto, family) {
		return "auto is not supported on this model (use a number)"
	}
	if own, ok := e.familyValues[family]; ok && contains(e.Values, s) && !contains(own, s) {
		return fmt.Sprintf("%s is not supported on this model (use %s)", s, strings.Join(own, " or "))
	}
	return ""
}

func contains(l []string, s string) bool {
	for _, x := range l {
		if x == s {
			return true
		}
	}
	return false
}

// CheckValue checks one value against an entry for a family; "" when it is valid.
func CheckValue(e *Entry, v any, family string) string { return checkValue(e, v, family) }

func checkValue(e *Entry, v any, family string) string {
	switch e.Type {
	case TypeBool:
		if _, ok := v.(bool); !ok {
			return "must be true or false"
		}
	case TypeEnum:
		s, _ := v.(string)
		vals := e.accepted(family)
		if !contains(vals, s) {
			return "must be one of " + strings.Join(vals, ", ")
		}
	case TypeText:
		if s, ok := v.(string); !ok || strings.TrimSpace(s) == "" {
			return "must be a text"
		}
	case TypePath:
		if s, ok := v.(string); !ok || strings.TrimSpace(s) == "" {
			return "must be a file path"
		}
	case TypeInt, TypeFloat:
		words := e.Words
		if e.Auto {
			words = append([]string{"auto"}, words...)
		}
		if s, isStr := v.(string); isStr && contains(words, s) {
			return ""
		}
		n, ok := number(v)
		if !ok {
			if len(words) > 0 {
				return "must be a number or " + strings.Join(words, " or ")
			}
			return "must be a number"
		}
		if e.Type == TypeInt && n != math.Trunc(n) {
			return "must be an integer"
		}
		if (e.Min != nil && (n < *e.Min || e.ExclMin && n == *e.Min)) || (e.Max != nil && n > *e.Max) {
			switch {
			case e.ExclMin && e.Max == nil:
				return "must be > " + fmtNum(*e.Min)
			case e.ExclMin:
				return "must be > " + fmtNum(*e.Min) + " and <= " + fmtNum(*e.Max)
			case e.Max == nil:
				return "must be >= " + fmtNum(*e.Min)
			case e.Min == nil:
				return "must be <= " + fmtNum(*e.Max)
			}
			return "must be " + fmtNum(*e.Min) + ".." + fmtNum(*e.Max)
		}
	}
	return ""
}

// ExtendsContext reports whether the options scale RoPE past the model's native window, so the
// training context is not an upper bound for the tuner.
func ExtendsContext(opts map[string]any) bool {
	if b, ok := opts["rope-yarn"].(bool); ok && b {
		return true
	}
	for _, k := range []string{"rope-yarn-factor", "rope-scaling-factor"} {
		if n, ok := number(opts[k]); ok && n > 1 {
			return true
		}
	}
	return false
}
