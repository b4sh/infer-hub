package llamacpp

import (
	"encoding/json"
	"fmt"
	"math"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"

	"infer-hub/internal/config"
	"infer-hub/internal/launch"
)

// Host is the address llama-server binds to.
const Host = "127.0.0.1"

var nameRE = regexp.MustCompile(`^[a-z0-9][a-z0-9-]*$`)

// reserved names and why a profile may not set them (§3.8); every `hf-*` name too.
var reserved = map[string]string{
	"model":         "comes from the profile's model field",
	"host":          "is set by the launcher (llama-server listens on " + Host + ")",
	"port":          "is set by the launcher (settings.serverPort)",
	"config":        "is set by the launcher",
	"models-preset": "is router mode, which the runner does not use",
	"models-dir":    "is router mode, which the runner does not use",
	// the runner reads llama-server's log on stderr: readiness, start errors, OOM (step-down),
	// usage and speed (§3.8); these would hide it or change its line format
	"log-disable":    "would hide the log the runner reads",
	"log-file":       "would move the log the runner reads",
	"log-prefix":     "would change the log lines the runner reads",
	"log-timestamps": "would change the log lines the runner reads",
	"log-colors":     "would change the log lines the runner reads",
	"log-jsonl":      "would change the log lines the runner reads",
}

// PathOptions may be relative to the models directory; the launch makes them absolute.
var PathOptions = []string{"mmproj", "model-draft"}

// NormalizeName is §3.6's name normalization: trimmed, lower case, `_` → `-`, leading `--` off.
func NormalizeName(k string) string {
	k = strings.ToLower(strings.TrimSpace(k))
	k = strings.ReplaceAll(k, "_", "-")
	return strings.TrimPrefix(k, "--")
}

// reservedWhy: k or its `no-` form (`no-log-prefix` is `--no-log-prefix`, the false of
// `log-prefix`) is reserved.
func reservedWhy(k string) (string, bool) {
	if why, ok := reserved[k]; ok {
		return why, true
	}
	if why, ok := reserved[strings.TrimPrefix(k, "no-")]; ok {
		return why, true
	}
	if strings.HasPrefix(k, "hf-") {
		return "downloads from Hugging Face, which the runner does not do", true
	}
	return "", false
}

// FormatValue renders a value as one argument; errors for what cannot be written (§3.6).
func FormatValue(v any) (string, error) {
	switch x := v.(type) {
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
		f, err := x.Float64()
		if err != nil || math.IsNaN(f) || math.IsInf(f, 0) {
			return "", fmt.Errorf("must be a finite number")
		}
		return string(x), nil
	case string:
		if strings.TrimSpace(x) == "" {
			return "", fmt.Errorf("must not be empty")
		}
		if strings.ContainsAny(x, "\r\n\x00") {
			return "", fmt.Errorf("must be a single line")
		}
		return x, nil
	default:
		return "", fmt.Errorf("must be a string, number or boolean")
	}
}

// normalize returns the options under their normalized names, and the errors of §3.6:
// malformed or reserved names, values that cannot be written, a name given twice.
func normalize(opts map[string]any) (map[string]any, []string) {
	keys := make([]string, 0, len(opts))
	for k := range opts {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	out := make(map[string]any, len(opts))
	from := map[string]string{}
	var probs []string
	for _, raw := range keys {
		k := NormalizeName(raw)
		if !nameRE.MatchString(k) {
			probs = append(probs, fmt.Sprintf("invalid option name %q", raw))
			continue
		}
		if why, ok := reservedWhy(k); ok {
			probs = append(probs, fmt.Sprintf("option %q %s", k, why))
			continue
		}
		if prev, dup := from[k]; dup {
			probs = append(probs, fmt.Sprintf("options %q and %q are the same option %q", prev, raw, k))
			continue
		}
		v := opts[raw]
		if _, isBool := v.(bool); !isBool {
			if _, err := FormatValue(v); err != nil {
				probs = append(probs, k+" "+err.Error())
				continue
			}
		}
		from[k] = raw
		out[k] = v
	}
	return out, probs
}

// Problems are the errors of a profile's options (§3.6): only what the launch cannot write.
func Problems(opts map[string]any) []string {
	_, probs := normalize(opts)
	return probs
}

// Validate checks a profile's own fields and its options (problems as *launch.Error).
func Validate(p *config.Profile, _ string) error {
	if err := p.Validate(); err != nil {
		return err
	}
	if probs := Problems(p.Options); len(probs) > 0 {
		return &launch.Error{Problems: probs}
	}
	return nil
}

// AbsPath makes a sidecar path absolute against the models directory.
func AbsPath(modelsDir, p string) string {
	if filepath.IsAbs(p) || modelsDir == "" {
		return p
	}
	return filepath.Join(modelsDir, p)
}

// order: the catalog's keys first in catalog order, then the rest by name.
func order(opts map[string]any) []string {
	var keys []string
	seen := map[string]bool{}
	for _, e := range catalog {
		if _, ok := opts[e.Key]; ok {
			keys = append(keys, e.Key)
			seen[e.Key] = true
		}
	}
	var rest []string
	for k := range opts {
		if !seen[k] {
			rest = append(rest, k)
		}
	}
	sort.Strings(rest)
	return append(keys, rest...)
}

// Build validates the profile (with overrides) and makes the argv after the exe (§3.8):
// `-m <abs model> --host 127.0.0.1 --port <port>`, `--alias <file name>` unless the profile
// sets one, then `--name value` per option, `--name` /
// `--no-name` for true / false, sidecar paths absolute. Launch.Ini is the .args file: the same
// arguments, one per line; Launch.Args holds them.
func Build(in launch.Input) (*launch.Launch, error) {
	p := in.Profile
	if err := p.Validate(); err != nil {
		return nil, err
	}
	merged := make(map[string]any, len(p.Options)+len(in.Overrides))
	for k, v := range p.Options {
		merged[k] = v
	}
	opts, probs := normalize(merged)
	for k, v := range in.Overrides {
		if v == nil {
			delete(opts, k)
		} else {
			opts[k] = v
		}
	}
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
	args := []string{"-m", modelPath, "--host", Host, "--port", strconv.Itoa(in.Port)}
	if _, ok := opts["alias"]; !ok {
		// without an alias llama-server reports the -m path as the model id (/v1/models)
		args = append(args, "--alias", DefaultAlias(modelPath))
	}
	for _, k := range order(opts) {
		switch v := opts[k].(type) {
		case bool:
			if v {
				args = append(args, "--"+k)
			} else {
				args = append(args, "--no-"+k)
			}
		default:
			s, err := FormatValue(v)
			if err != nil {
				return nil, &launch.Error{Problems: []string{k + " " + err.Error()}}
			}
			for _, po := range PathOptions {
				if k == po {
					s = AbsPath(in.ModelsDir, s)
				}
			}
			args = append(args, "--"+k, s)
		}
	}
	return &launch.Launch{Ini: strings.Join(args, "\n") + "\n", ModelPath: modelPath, Options: opts, Args: args}, nil
}

var splitRE = regexp.MustCompile(`(?i)-\d{5}-of-\d{5}$`)

// DefaultAlias is the model id llama-server reports when the profile sets no alias: the GGUF
// file name without `.gguf` and without a split suffix (`-00001-of-00003`).
func DefaultAlias(modelPath string) string {
	name := filepath.Base(modelPath)
	if strings.EqualFold(filepath.Ext(name), ".gguf") {
		name = name[:len(name)-len(".gguf")]
	}
	return splitRE.ReplaceAllString(name, "")
}

// Write builds the argv and writes the .args file atomically to path.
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

// Argv is the exe followed by the launch's arguments.
func Argv(exe string, args []string) []string { return append([]string{exe}, args...) }

// Dir is the working directory: the exe's folder (its DLLs are there).
func Dir(exe string) string { return filepath.Dir(exe) }

// NormalizeKeys returns opts with each name normalized (NormalizeName), so the rest of the runner
// (context, step-down, the UI) reads `ctx-size` however it was written (`--ctx-size`,
// `CTX_SIZE`). Names that are malformed or that two keys normalize to stay as they are: the
// launch's checks report them. Nil stays nil.
func NormalizeKeys(opts map[string]any) map[string]any {
	if opts == nil {
		return nil
	}
	count := map[string]int{}
	for raw := range opts {
		count[NormalizeName(raw)]++
	}
	out := make(map[string]any, len(opts))
	for raw, v := range opts {
		k := NormalizeName(raw)
		if !nameRE.MatchString(k) || count[k] > 1 {
			k = raw
		}
		out[k] = v
	}
	return out
}

// UnsetContext is the context llama-server uses without ctx-size: with fit off the model's
// trained context (`<arch>.context_length` in the GGUF header), with fit on the one fit picks,
// known only from the log (0; also 0 when the header has none).
func UnsetContext(opts map[string]any, modelPath string) int {
	if !FitOff(opts) {
		return 0
	}
	h, err := CachedHeader(modelPath)
	if err != nil || h.Arch == "" {
		return 0
	}
	if n, ok := h.Int(h.Arch + ".context_length"); ok && n > 0 && n <= math.MaxInt32 {
		return int(n)
	}
	return 0
}
