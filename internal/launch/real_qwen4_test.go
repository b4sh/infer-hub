//go:build e2e

package launch

// Stage 20.1: Qwen4 on the real ninfer-serve. Prints the components of the model and the n-gram
// table, starts the reference set (table, host experts, vision, 118784 context), the model
// without its table, and each option alone on top of the reference set; records accepted /
// rejected. The launch files are written directly (no runner validation: the runner does not
// know the family yet). Needs env NINFER_SERVE, NINFER_MODELS; optional NINFER_QWEN4_MODEL,
// NINFER_QWEN4_TABLE (file names in NINFER_MODELS), NINFER_QWEN4_CONTEXT (default 118784),
// NINFER_QWEN4_ONLY (substring filter on variant names), NINFER_START_TIMEOUT (seconds).
// No other ninfer-serve may be running.
//
//	go test -tags e2e -run TestRealQwen4 -v -timeout 180m ./internal/launch/

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"testing"

	"infer-hub/internal/memopts"
)

func TestRealQwen4(t *testing.T) {
	serve, modelsDir := os.Getenv("NINFER_SERVE"), os.Getenv("NINFER_MODELS")
	if serve == "" || modelsDir == "" {
		t.Skip("set NINFER_SERVE and NINFER_MODELS")
	}
	env := func(k, def string) string {
		if v := os.Getenv(k); v != "" {
			return v
		}
		return def
	}
	model := filepath.Join(modelsDir, env("NINFER_QWEN4_MODEL", "Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer"))
	table := filepath.Join(modelsDir, env("NINFER_QWEN4_TABLE", "Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer"))
	ctx, _ := strconv.Atoi(env("NINFER_QWEN4_CONTEXT", "118784"))
	only := os.Getenv("NINFER_QWEN4_ONLY")

	for _, f := range []string{model, table} {
		m, err := memopts.ReadManifest(f)
		if err != nil {
			t.Fatalf("%s: %v", filepath.Base(f), err)
		}
		var comps []string
		for k, c := range m.Components {
			comps = append(comps, k+"="+c.ModelType)
		}
		sort.Strings(comps)
		t.Logf("%s: version %d, %s", filepath.Base(f), m.Version, strings.Join(comps, ", "))
	}

	reference := map[string]any{
		"ngram-table": table, "model-id": "qwen4-35b-a3b", "expert-residency": "host",
		"vision": true, "max-context": ctx,
	}
	type variant struct {
		name string
		opts map[string]any // on top of the reference set; nil value = left out
	}
	vs := []variant{{"reference", nil}, {"no ngram-table", map[string]any{"ngram-table": nil}}}
	add := func(name string, kv ...any) {
		o := map[string]any{}
		for i := 0; i < len(kv); i += 2 {
			o[kv[i].(string)] = kv[i+1]
		}
		vs = append(vs, variant{name, o})
	}
	for _, r := range []string{"cpu", "overlay", "resident"} {
		add("vision-residency="+r, "vision-residency", r)
	}
	for _, d := range []string{"fp16", "int8", "fp8", "rk8v4", "rk4v4", "rk4v4-e8", "rk2v4-e8", "nvfp4", "k8v4", "bf16p", "mxfp8"} {
		add("kv-dtype="+d, "kv-dtype", d)
	}
	for _, k := range []string{"65536", "all", "auto"} {
		add("kv-resident="+k, "kv-resident", k)
	}
	add("ngram-residency=ram-hot+ngram-ram-mib=4096", "ngram-residency", "ram-hot", "ngram-ram-mib", 4096)
	add("ngram-residency=disk+ngram-ram-mib=2048", "ngram-residency", "disk", "ngram-ram-mib", 2048)
	add("expert-cache-mib=auto", "expert-cache-mib", "auto")
	add("expert-cache-mib=4096", "expert-cache-mib", 4096)
	add("expert-tail-skip=7", "expert-tail-skip", 7)
	add("expert-residency=disk", "expert-residency", "disk")
	add("draft-tokens=2", "draft-tokens", 2)
	add("cuda-graph=true", "cuda-graph", true)
	add("spec=mtp", "spec", "mtp")
	add("spec=mtp+draft-tokens=2", "spec", "mtp", "draft-tokens", 2)
	add("spec=none", "spec", "none")
	add("spec=dflash2", "spec", "dflash2")
	add("rope-yarn", "rope-yarn", true)
	add("gdn-state-fp16", "gdn-state-fp16", true)
	add("embedding-residency=host", "embedding-residency", "host")

	// Startup lines worth keeping from the reference run: experts, cache, KV, n-gram, drafting.
	info := regexp.MustCompile(`(?i)expert|ngram|n-gram|capacity|kv|spec|draft|mtp|vision|graph|pinned|cache|memory`)
	var out strings.Builder
	fmt.Fprintf(&out, "\n| variant | result | capacity / error |\n|---|---|---|\n")
	var refLines []string
	refOK := false
	for _, v := range vs {
		if only != "" && v.name != "reference" && !strings.Contains(v.name, only) {
			continue
		}
		opts := map[string]any{}
		for k, val := range reference {
			opts[k] = val
		}
		for k, val := range v.opts {
			if val == nil {
				delete(opts, k)
			} else {
				opts[k] = val
			}
		}
		ini := filepath.Join(t.TempDir(), "qwen4.ini")
		if err := os.WriteFile(ini, []byte(rawIni(model, opts)), 0o644); err != nil {
			t.Fatal(err)
		}
		var keep func(string) bool
		if v.name == "reference" {
			keep = info.MatchString
		}
		r := runIni(t, serve, ini, keep)
		res, detail := "accepted", r.capacity
		if !r.ok {
			res, detail = "rejected", r.err
		}
		if v.name == "reference" {
			refLines, refOK = r.lines, r.ok
		}
		line := fmt.Sprintf("| %s | %s | %s |\n", v.name, res, detail)
		t.Log(strings.TrimSpace(line))
		out.WriteString(line)
	}
	t.Logf("reference startup lines:\n%s", strings.Join(refLines, "\n"))
	t.Log(out.String())
	if !refOK {
		t.Fatal("the reference set does not start")
	}
}

// rawIni writes a launch file without the runner's validation.
func rawIni(model string, opts map[string]any) string {
	var b strings.Builder
	fmt.Fprintf(&b, "model = %s\n", model)
	keys := make([]string, 0, len(opts))
	for k := range opts {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		fmt.Fprintf(&b, "%s = %v\n", k, opts[k])
	}
	return b.String()
}
