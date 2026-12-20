// Package launch turns a profile into a ninfer-serve launch file (`key = value` ini) and argv.
// The launcher owns host, port, config, model and structured-output; a profile cannot set them.
package launch

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"regexp"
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

var keyRE = regexp.MustCompile(`^[a-z0-9][a-z0-9-]*$`)

// reserved keys and why a profile may not set them.
var reserved = map[string]string{
	"host":              "is set by the launcher (always " + Host + ")",
	"port":              "is set by the launcher (settings.serverPort)",
	"config":            "is set by the launcher",
	"model":             "comes from the profile's model field",
	"structured-output": "is always on",
}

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
	Options   map[string]any // effective options after overrides (without model/structured-output)
	Args      []string       // the argv after the exe, for engines that take options there (llama.cpp)
}

// Error lists every validation problem.
type Error struct{ Problems []string }

func (e *Error) Error() string { return "invalid launch options: " + strings.Join(e.Problems, "; ") }

// Validate checks option names and values of a profile (and its own fields); the model's family
// comes from its file in modelsDir (§3.1).
func Validate(p *config.Profile, modelsDir string) error {
	if err := p.Validate(); err != nil {
		return err
	}
	if probs := problems(p.Options, modelsDir, p.ModelPath(modelsDir)); len(probs) > 0 {
		return &Error{probs}
	}
	return nil
}

// problems is validateOptions for the model's family plus the n-gram table checks.
func problems(opts map[string]any, modelsDir, modelPath string) []string {
	return append(validateOptions(opts, memopts.Family(modelPath)), tableProblems(opts, modelsDir, modelPath)...)
}

// TablePath resolves an ngram-table value against modelsDir (absolute paths are kept).
func TablePath(modelsDir, table string) string {
	if filepath.IsAbs(table) {
		return filepath.Clean(table)
	}
	return filepath.Join(modelsDir, table)
}

// tableProblems (§3.3): ngram-table names an existing n-gram table that matches the model; a
// model that stores its table separately needs one. A model whose manifest cannot be read is
// not checked against the table.
func tableProblems(opts map[string]any, modelsDir, modelPath string) []string {
	model, merr := memopts.CachedManifest(modelPath)
	v, set := opts["ngram-table"]
	if !set {
		if merr == nil && model.NeedsTable() {
			return []string{"the model needs its n-gram table (set ngram-table; it is stored in a separate .ninfer file)"}
		}
		return nil
	}
	s, ok := v.(string)
	if !ok || strings.TrimSpace(s) == "" {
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

// validateOptions checks names, reserved keys, common values and the memory / context catalog
// (§3.1) for the model family; other keys are free and only checked for a printable value.
func validateOptions(opts map[string]any, family string) []string {
	var probs []string
	for _, k := range sortedKeys(opts) {
		v := opts[k]
		if !keyRE.MatchString(k) {
			probs = append(probs, fmt.Sprintf("invalid option name %q", k))
			continue
		}
		if why, ok := reserved[k]; ok {
			probs = append(probs, fmt.Sprintf("option %q %s", k, why))
			continue
		}
		if msg := checkValue(k, v); msg != "" {
			probs = append(probs, k+" "+msg)
		}
	}
	if opts["spec"] == "mtp" && opts["draft-tokens"] == nil {
		probs = append(probs, "spec mtp needs draft-tokens (1..15; ninfer's own default is 3)")
	}
	probs = append(probs, visionProblems(opts, family)...)
	return append(probs, memopts.Validate(opts, family)...)
}

func checkValue(k string, v any) string {
	if _, err := formatValue(v); err != nil {
		return err.Error()
	}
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
		if s, ok := v.(string); !ok || s == "" {
			return "must be a non-empty string"
		}
	}
	return ""
}

// visionProblems: Inkling 2's vision tower runs only on the GPU, so with vision on it needs
// vision-residency overlay or resident (ninfer's default, cpu, is rejected; SPEC §8 Stage 13.2).
func visionProblems(opts map[string]any, family string) []string {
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

// formatValue renders an option value for the ini file.
func formatValue(v any) (string, error) {
	switch x := v.(type) {
	case bool:
		return strconv.FormatBool(x), nil
	case int:
		return strconv.Itoa(x), nil
	case int64:
		return strconv.FormatInt(x, 10), nil
	case float64:
		if math.IsNaN(x) || math.IsInf(x, 0) {
			return "", fmt.Errorf("must be a finite number")
		}
		return strconv.FormatFloat(x, 'f', -1, 64), nil
	case json.Number:
		if _, err := x.Float64(); err != nil {
			return "", fmt.Errorf("must be a number")
		}
		return string(x), nil
	case string:
		if x == "" || strings.TrimSpace(x) != x {
			return "", fmt.Errorf("must not be empty or have surrounding spaces")
		}
		if strings.ContainsAny(x, "\r\n\x00") {
			return "", fmt.Errorf("must be a single line")
		}
		return x, nil
	default:
		return "", fmt.Errorf("must be a string, number or boolean")
	}
}

// Build validates the profile (with overrides applied) and renders the launch file.
func Build(in Input) (*Launch, error) {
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
			delete(opts, k) // nil override removes the option
		} else {
			opts[k] = v
		}
	}
	if probs := problems(opts, in.ModelsDir, p.ModelPath(in.ModelsDir)); len(probs) > 0 {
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
		if k == "ngram-table" {
			s = TablePath(in.ModelsDir, s) // absolute, like model (§3.3)
		}
		fmt.Fprintf(&b, "%s = %s\n", k, s)
	}
	b.WriteString("structured-output = true\n")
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
