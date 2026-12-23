// Package launch turns a profile into a ninfer-serve launch file (`key = value` ini) and argv.
// The launcher owns host, port, config and model; a profile cannot set them.
package launch

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"
	"time"

	"infer-hub/internal/config"
	"infer-hub/internal/memopts"
)

// Host is the only address ninfer-serve binds to.
const Host = "127.0.0.1"

// CommonKeys are the editor's fixed fields, written in this order after `model`.
var CommonKeys = []string{"model-id", "max-context", "spec", "max-concurrency", "prefill-chunk", "default-max-tokens"}

// VisionResidencies are the accepted values of `vision-residency` (ninfer default cpu).
var VisionResidencies = []string{"cpu", "overlay", "resident"}

// SpecValues are the accepted values of `spec`.
var SpecValues = []string{"none", "mtp", "dflash", "dflash2", "dspark", "dspine"}

// reserved keys and why a profile may not set them.
var reserved = map[string]string{
	"host":   "is set by the launcher (always " + Host + ")",
	"port":   "is set by the launcher (settings.serverPort)",
	"config": "is set by the launcher",
	"model":  "comes from the profile's model field",
}

var rules = Rules{
	Reserved: func(name string) (string, bool) { why, ok := reserved[name]; return why, ok },
	Value:    func(v any) error { _, err := formatValue(v); return err },
}

// NormalizeKeys returns opts under the names the launch writes (§3.6).
func NormalizeKeys(opts map[string]any) map[string]any { return rules.Normalize(opts) }

// Input is what Build needs.
type Input struct {
	Profile   *config.Profile
	ModelsDir string
	// Overrides replace profile options (e.g. max-context during step-down or tuner probes).
	Overrides map[string]any
	Version   string    // infer-hub version for the header comment
	Now       time.Time // header timestamp
	// Port is the server port; Basalt writes it into the launch JSON (ninfer takes it in argv).
	Port int
}

// Launch is the generated launch file and the effective options.
type Launch struct {
	Ini       string
	ModelPath string
	Options   map[string]any // effective options after overrides (without model, the model's sampling values and the structured-output default)
	Args      []string       // the argv after the exe, for engines that take options there (llama.cpp)
}

// Error lists every problem that refuses a save or start (§3.6).
type Error struct{ Problems []string }

func (e *Error) Error() string { return "invalid launch options: " + strings.Join(e.Problems, "; ") }

// Validate checks a profile's own fields and its options: only what the launch file cannot hold
// is an error (§3.6), the rest is in Warnings.
func Validate(p *config.Profile) error {
	if err := p.Validate(); err != nil {
		return err
	}
	if _, probs := rules.Check(p.Options); len(probs) > 0 {
		return &Error{probs}
	}
	return nil
}

// Warnings are the option checks that do not stop a save or start (§3.6): common values, the
// memory / context catalog for the family of the model at modelPath, vision, spec and the n-gram
// table. Options with errors (Validate) are skipped.
func Warnings(opts map[string]any, modelsDir, modelPath string) []string {
	opts, _ = rules.Check(opts)
	return append(optionWarnings(opts, memopts.Family(modelPath)), tableWarnings(opts, modelsDir, modelPath)...)
}

// TablePath resolves an ngram-table value against modelsDir (absolute paths are kept).
func TablePath(modelsDir, table string) string {
	if filepath.IsAbs(table) {
		return filepath.Clean(table)
	}
	return filepath.Join(modelsDir, table)
}

// tableWarnings (§3.3): ngram-table names an existing n-gram table that matches the model; a
// model that stores its table separately needs one. A model whose manifest cannot be read is
// not checked against the table.
func tableWarnings(opts map[string]any, modelsDir, modelPath string) []string {
	model, merr := memopts.CachedManifest(modelPath)
	v, set := opts["ngram-table"]
	if !set {
		if merr == nil && model.NeedsTable() {
			return []string{"the model needs its n-gram table (set ngram-table; it is stored in a separate .ninfer file)"}
		}
		return nil
	}
	s, ok := v.(string)
	if !ok {
		return nil // reported by the catalog check
	}
	path := TablePath(modelsDir, s)
	if !filepath.IsAbs(path) {
		return []string{"ngram-table path is not absolute (models directory not set?): " + path}
	}
	if st, err := os.Stat(path); err != nil || !st.Mode().IsRegular() {
		return []string{"ngram-table file not found: " + path}
	}
	table, err := memopts.CachedManifest(path)
	if err != nil {
		return []string{"ngram-table cannot be read: " + err.Error()}
	}
	if !table.IsNgramTable() {
		return []string{"ngram-table is not an n-gram table file: " + path}
	}
	if merr == nil && !model.TableMatches(table) {
		return []string{"ngram-table does not match the model (vocab size, n-gram size or heads differ): " + path}
	}
	return nil
}

// optionWarnings checks common values and the memory / context catalog (§3.1) for the model
// family; other keys are free.
func optionWarnings(opts map[string]any, family string) []string {
	var probs []string
	for _, k := range sortedKeys(opts) {
		if msg := checkValue(k, opts[k]); msg != "" {
			probs = append(probs, k+" "+msg)
		}
	}
	if opts["spec"] == "mtp" && opts["draft-tokens"] == nil {
		probs = append(probs, "spec mtp needs draft-tokens (1..15; ninfer's own default is 3)")
	}
	probs = append(probs, visionWarnings(opts, family)...)
	return append(probs, memopts.Validate(opts, family)...)
}

func checkValue(k string, v any) string {
	n, isInt := asInt(v)
	switch k {
	case "max-context", "default-max-tokens":
		if !isInt || n <= 0 {
			return "must be a positive integer"
		}
	case "prefill-chunk":
		if !isInt || n <= 0 || n%128 != 0 {
			return "must be a positive multiple of 128"
		}
	case "max-concurrency":
		if v == "auto" {
			return ""
		}
		if !isInt || n < 1 || n > 64 {
			return "must be 1..64 or auto"
		}
	case "device":
		if !isInt || n < 0 {
			return "must be a device index >= 0"
		}
	case "vision":
		if _, ok := v.(bool); !ok {
			return "must be true or false"
		}
	case "vision-max-merged":
		if !isInt || n < 64 || n > 16384 {
			return "must be an integer 64..16384"
		}
	case "vision-residency":
		s, _ := v.(string)
		for _, ok := range VisionResidencies {
			if s == ok {
				return ""
			}
		}
		return "must be one of " + strings.Join(VisionResidencies, ", ")
	case "spec":
		s, _ := v.(string)
		for _, ok := range SpecValues {
			if s == ok {
				return ""
			}
		}
		return "must be one of " + strings.Join(SpecValues, ", ")
	case "model-id":
		if _, ok := v.(string); !ok {
			return "must be a non-empty string"
		}
	case "structured-output":
		if on, ok := v.(bool); !ok {
			return "must be true or false"
		} else if !on {
			return "false: tool calls are not held to their schema"
		}
	}
	return ""
}

// visionWarnings: Inkling 2's vision tower runs only on the GPU, so with vision on it needs
// vision-residency overlay or resident (ninfer's default, cpu, is rejected; SPEC §8 Stage 13.2).
func visionWarnings(opts map[string]any, family string) []string {
	if allowed := memopts.VisionResidencies(family); allowed != nil {
		if r, ok := opts["vision-residency"].(string); ok && !slices.Contains(allowed, r) {
			return []string{fmt.Sprintf("vision-residency %s is not supported on this model (use %s)", r, strings.Join(allowed, " or "))}
		}
		return nil
	}
	if family != memopts.FamilyInkling2 {
		return nil
	}
	if r, _ := opts["vision-residency"].(string); r == "cpu" {
		return []string{"vision-residency cpu is not supported on Inkling 2 (use overlay or resident)"}
	}
	if on, _ := opts["vision"].(bool); on && opts["vision-residency"] == nil {
		return []string{"vision on Inkling 2 needs vision-residency overlay or resident (ninfer's default cpu is not supported)"}
	}
	return nil
}

// asInt returns v as an integer when it is an integral number.
func asInt(v any) (int64, bool) {
	switch x := v.(type) {
	case int:
		return int64(x), true
	case int64:
		return x, true
	case json.Number:
		n, err := strconv.ParseInt(string(x), 10, 64)
		return n, err == nil
	case float64:
		if x == math.Trunc(x) && math.Abs(x) < 1<<53 {
			return int64(x), true
		}
	}
	return 0, false
}

// formatValue renders an option value for the ini file, which drops surrounding spaces.
func formatValue(v any) (string, error) {
	if b, ok := v.(bool); ok {
		return strconv.FormatBool(b), nil
	}
	s, err := FormatValue(v)
	if err == nil && strings.TrimSpace(s) != s {
		err = fmt.Errorf("must not have surrounding spaces")
	}
	return s, err
}

// Build validates the profile (with overrides applied) and renders the launch file.
func Build(in Input) (*Launch, error) {
	p := in.Profile
	if err := p.Validate(); err != nil {
		return nil, err
	}
	opts, probs := rules.Check(rules.Merge(p.Options, in.Overrides))
	if len(probs) > 0 {
		return nil, &Error{probs}
	}
	modelPath := p.ModelPath(in.ModelsDir)
	if !filepath.IsAbs(modelPath) {
		return nil, &Error{[]string{"model path is not absolute (models directory not set?): " + modelPath}}
	}
	if strings.ContainsAny(modelPath, "\r\n") {
		return nil, &Error{[]string{"model path must be a single line"}}
	}

	var b strings.Builder
	version := in.Version
	if version == "" {
		version = "dev"
	}
	fmt.Fprintf(&b, "; generated by infer-hub %s from profile %s at %s; do not edit\n",
		version, p.ID, in.Now.Format(time.RFC3339))
	fmt.Fprintf(&b, "model = %s\n", modelPath)
	for _, k := range orderedKeys(opts) {
		s, _ := formatValue(opts[k])
		if _, isStr := opts[k].(string); k == "ngram-table" && isStr {
			s = TablePath(in.ModelsDir, s) // absolute, like model (§3.3)
		}
		fmt.Fprintf(&b, "%s = %s\n", k, s)
	}
	// ninfer does not read the model's sampling values (§3.7, §8 Stage 34.1): write those the
	// profile does not change, so it runs with what the editor shows.
	model := memopts.Sampling(modelPath)
	for _, k := range memopts.SamplingKeys {
		if _, set := opts[k]; set {
			continue
		}
		if v, ok := model[k]; ok {
			s, _ := formatValue(v)
			fmt.Fprintf(&b, "%s = %s\n", k, s)
		}
	}
	if _, set := opts["structured-output"]; !set {
		b.WriteString("structured-output = true\n") // the runner's default (§3.6)
	}
	return &Launch{Ini: b.String(), ModelPath: modelPath, Options: opts}, nil
}

// Argv is the command line: exe --config ini --host 127.0.0.1 --port N.
func Argv(serveExe, iniPath string, port int) []string {
	return []string{serveExe, "--config", iniPath, "--host", Host, "--port", strconv.Itoa(port)}
}

// Write builds the launch file and writes it atomically to iniPath.
func Write(in Input, iniPath string) (*Launch, error) {
	l, err := Build(in)
	if err != nil {
		return nil, err
	}
	if err := config.WriteFileAtomic(iniPath, []byte(l.Ini)); err != nil {
		return nil, err
	}
	return l, nil
}

// orderedKeys: common keys in CommonKeys order, then the rest sorted.
func orderedKeys(opts map[string]any) []string {
	out := []string{}
	common := map[string]bool{}
	for _, k := range CommonKeys {
		common[k] = true
		if _, ok := opts[k]; ok {
			out = append(out, k)
		}
	}
	for _, k := range sortedKeys(opts) {
		if !common[k] {
			out = append(out, k)
		}
	}
	return out
}

func sortedKeys(m map[string]any) []string {
	ks := make([]string, 0, len(m))
	for k := range m {
		ks = append(ks, k)
	}
	sort.Strings(ks)
	return ks
}
