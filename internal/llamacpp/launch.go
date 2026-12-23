package llamacpp

import (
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

var rules = launch.Rules{Reserved: reservedWhy, Value: launch.CheckValue}

// Problems are the errors of a profile's options (§3.6): only what the launch cannot write.
func Problems(opts map[string]any) []string {
	_, probs := rules.Check(opts)
	return probs
}

// Validate checks a profile's own fields and its options (problems as *launch.Error).
func Validate(p *config.Profile) error {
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

// order: the keys of catalog first in its order, then the rest (those of added too) by name.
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
	opts, probs := rules.Check(p.Options)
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
			s, err := launch.FormatValue(v)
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

// NormalizeKeys returns opts under the names the launch writes (`--ctx-size`, `CTX_SIZE` →
// `ctx-size`).
func NormalizeKeys(opts map[string]any) map[string]any { return rules.Normalize(opts) }

// UnsetContext is the context llama-server uses without ctx-size: with fit off the model's
// trained context (`<arch>.context_length` in the GGUF header), with fit on the one fit picks,
// known only from the log (0; also 0 when the header has none).
func UnsetContext(opts map[string]any, modelPath string) int {
	if !FitOff(opts) {
		return 0
	}
	return CtxTrain(modelPath)
}

// CtxTrain is the model's trained context (`<arch>.context_length` in the GGUF header; 0 when it
// has none).
func CtxTrain(modelPath string) int {
	h, err := CachedHeader(modelPath)
	if err != nil || h.Arch == "" {
		return 0
	}
	if n, ok := h.Int(h.Arch + ".context_length"); ok && n > 0 && n <= math.MaxInt32 {
		return int(n)
	}
	return 0
}
