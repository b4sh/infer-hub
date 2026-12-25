package memopts

import (
	"reflect"
	"testing"

	"infer-hub/internal/memopts/memtest"
)

// Stage 42.3: what ninfer takes on Muse Glimmer (§8, Stage 42.1).
func TestMuseGlimmerFamily(t *testing.T) {
	fam := FamilyMuseGlimmer
	if got := Family(writeFile(t, t.TempDir(), "renamed.ninfer", memtest.File4(memtest.MuseModel, ""))); got != fam {
		t.Errorf("manifest family %q", got)
	}
	if got := Family("Muse-Glimmer-1.5-30B-missing.ninfer"); got != fam {
		t.Errorf("name rule %q", got)
	}
	for key, want := range map[string][]string{
		"embedding-residency": {"auto", "device", "host"},
		"spec":                {"none", "dflash2"},
		"vision-residency":    {"overlay", "resident"},
		"kv-dtype":            {"bf16", "fp16", "int8", "fp8", "mxfp8", "rk8v4", "rk4v4", "rk4v4-e8", "rk2v4-e8", "nvfp4", "k8v4"},
	} {
		if got := valuesOf(fam, key); !reflect.DeepEqual(got, want) {
			t.Errorf("%s: %v, want %v", key, got, want)
		}
	}
	for _, e := range For(fam) {
		switch e.Key {
		case "max-concurrency":
			if e.Auto {
				t.Error("max-concurrency takes auto")
			}
		case "kv-dtype":
			if !reflect.DeepEqual(e.LosslessValues, []string{"bf16", "fp16"}) {
				t.Errorf("lossless %v", e.LosslessValues)
			}
		case "lm-head-q6", "lm-head-q4", "embedding-q6", "embedding-q4", "gdn-state-fp16", "kv-resident", "rope-yarn", "loop-kv", "ngram-table":
			t.Errorf("%s offered", e.Key)
		}
	}
	for _, c := range []struct {
		opts map[string]any
		want []string
	}{
		{map[string]any{"embedding-residency": "host", "kv-dtype": "nvfp4", "spec": "dflash2", "draft-tokens": 8, "vision-residency": "overlay", "max-concurrency": 2}, nil},
		{map[string]any{"spec": "mtp", "draft-tokens": 3}, []string{"spec mtp is not supported on this model (use none or dflash2)"}},
		{map[string]any{"vision-residency": "cpu"}, []string{"vision-residency cpu is not supported on this model (use overlay or resident)"}},
		{map[string]any{"max-concurrency": "auto"}, []string{"max-concurrency auto is not supported on this model (use a number)"}},
		{map[string]any{"rope-yarn": true}, []string{"rope-yarn is only for Qwen3.5-core (Qwen3.5/3.6/3.8) or Qwen4 / Flash-Next models"}},
		{map[string]any{"kv-dtype": "bf16p"}, []string{"kv-dtype must be one of bf16, fp16, int8, fp8, mxfp8, rk8v4, rk4v4, rk4v4-e8, rk2v4-e8, nvfp4, k8v4"}},
	} {
		if got := Validate(c.opts, fam); !reflect.DeepEqual(got, c.want) {
			t.Errorf("%v: %q, want %q", c.opts, got, c.want)
		}
	}
	// the catalog itself keeps the general values
	if e, _ := Get("max-concurrency"); !e.Auto {
		t.Error("catalog entry changed")
	}
}
