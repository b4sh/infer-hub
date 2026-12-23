package llamacpp

import (
	"fmt"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"

	"infer-hub/internal/launch"
	"infer-hub/internal/memopts"
)

func catalogEntry(key string) (memopts.Entry, bool) {
	for _, e := range slices.Concat(catalog, added) {
		if e.Key == key {
			return e, true
		}
	}
	return memopts.Entry{}, false
}

// Warnings are the catalog's checks of a profile's options (§3.6): they do not stop a save or
// a start. An option outside the catalog, a value outside its list or range, a draft spec-type
// without model-draft, model-draft without a draft spec-type, a sidecar outside the model's
// folder. modelPath is the model's absolute path. Options with errors (Problems) are skipped.
func Warnings(opts map[string]any, modelsDir, modelPath string) []string {
	norm, _ := rules.Check(opts)
	keys := make([]string, 0, len(norm))
	for k := range norm {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	var out []string
	for _, k := range keys {
		v := norm[k]
		if k == "verbosity" || k == "log-verbosity" {
			s, _ := launch.FormatValue(v) // Check dropped values that cannot be written
			if n, err := strconv.Atoi(s); err == nil && n < 3 {
				out = append(out, fmt.Sprintf("%s %d hides llama-server's info lines: no usage, speed or capacity in the Monitor (3 or more keeps them)", k, n))
			}
		}
		e, ok := catalogEntry(k)
		if !ok {
			out = append(out, fmt.Sprintf("%s is not in the runner's catalog: passed to llama-server as --%s", k, k))
			continue
		}
		if k == "spec-type" {
			if s, isStr := v.(string); isStr {
				for _, t := range strings.Split(s, ",") {
					if t = strings.TrimSpace(t); !contains(SpecTypes, t) {
						out = append(out, fmt.Sprintf("spec-type %s is not one of %s", t, strings.Join(SpecTypes, ", ")))
					}
				}
				continue
			}
		}
		if msg := memopts.CheckValue(&e, v, ""); msg != "" {
			out = append(out, k+" "+msg)
		}
	}
	spec, _ := norm["spec-type"].(string)
	drafting := false
	for _, t := range strings.Split(spec, ",") {
		if strings.HasPrefix(strings.TrimSpace(t), "draft-") {
			drafting = true
		}
	}
	_, hasDraft := norm["model-draft"]
	switch {
	case drafting && !hasDraft:
		out = append(out, fmt.Sprintf("spec-type %s needs model-draft (a drafter file)", spec))
	case hasDraft && !drafting:
		out = append(out, "model-draft is set but spec-type is not a draft-* type: the drafter is loaded but not used")
	}
	if _, hasCtx := norm["ctx-size"]; hasDraft && !hasCtx && !FitOff(opts) {
		// review of Stage 36 on the real server: fit gives the whole free memory to the context
		// and the drafter's cudaMalloc fails at start
		out = append(out, "model-draft without ctx-size: fit does not measure the drafter and gives the context all free GPU memory, so the drafter cannot load; set ctx-size")
	}
	if modelPath != "" {
		dir := filepath.Dir(modelPath)
		for _, k := range PathOptions {
			s, isStr := norm[k].(string)
			if !isStr || strings.TrimSpace(s) == "" {
				continue
			}
			if !strings.EqualFold(filepath.Clean(filepath.Dir(AbsPath(modelsDir, s))), filepath.Clean(dir)) {
				out = append(out, fmt.Sprintf("%s %s is not in the model's folder: check it belongs to this model", k, s))
			}
		}
	}
	return out
}

func contains(l []string, s string) bool {
	for _, x := range l {
		if x == s {
			return true
		}
	}
	return false
}
