package memopts_test

import (
	"math"
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"infer-hub/internal/memopts"
	"infer-hub/internal/memopts/memtest"
)

// Stage 34.2: the values of generation_config.json; a missing or unreadable one is left out.
func TestSamplingFromGenerationConfig(t *testing.T) {
	type vals = map[string]float64
	for i, c := range []struct {
		name, cfg string
		shift     int
		want      vals
	}{
		{"all", `{"temperature":0.6,"top_p":0.95,"top_k":20,"min_p":0.05,"presence_penalty":1.5,"frequency_penalty":0.1,"repetition_penalty":1.1,"do_sample":true}`, 0,
			vals{"temperature": 0.6, "top-p": 0.95, "top-k": 20, "min-p": 0.05, "presence-penalty": 1.5, "frequency-penalty": 0.1}},
		{"some", `{"temperature":1.0,"eos_token_id":[1,2]}`, 0, vals{"temperature": 1}},
		{"zero is a value", `{"temperature":0,"top_k":0}`, 0, vals{"temperature": 0, "top-k": 0}},
		{"none", `{"eos_token_id":1}`, 0, nil},
		{"bad values", `{"temperature":null,"top_p":"0.9","top_k":[1],"min_p":0.1}`, 0, vals{"min-p": 0.1}},
		{"outside ninfer's range", `{"temperature":-1,"top_p":1.5,"top_k":100,"min_p":0.1}`, 0, vals{"min-p": 0.1}},
		{"not whole top_k", `{"top_k":2.5}`, 0, nil},
		{"broken JSON", `{"temperature":`, 0, nil},
		{"past the end", `{"temperature":1}`, 1, nil},
		{"huge offset", `{"temperature":1}`, math.MaxInt64 - 100, nil},
		{"negative offset", `{"temperature":1}`, -1000, nil},
	} {
		t.Run(c.name, func(t *testing.T) {
			p := filepath.Join(t.TempDir(), "m.ninfer")
			if err := os.WriteFile(p, memtest.WithGenerationConfig(c.cfg, c.shift), 0o644); err != nil {
				t.Fatal(err)
			}
			if got := memopts.Sampling(p); !reflect.DeepEqual(got, c.want) {
				t.Errorf("case %d: %v, want %v", i, got, c.want)
			}
			if memopts.Family(p) != memopts.FamilyQwen35Core { // the manifest is read all the same
				t.Error("family lost")
			}
		})
	}
	dir := t.TempDir()
	for name, man := range map[string]string{
		"no objects":  `{"components":{"text":{"config":{"model_type":"qwen3_5_text"}}}}`,
		"objects map": `{"components":{"text":{"config":{"model_type":"qwen3_5_text"}}},"objects":{"a":1}}`,
	} {
		p := memtest.Write(t, dir, name+".ninfer", man)
		if memopts.Sampling(p) != nil || memopts.Family(p) != memopts.FamilyQwen35Core {
			t.Errorf("%s: %v, family %q", name, memopts.Sampling(p), memopts.Family(p))
		}
	}
	if memopts.Sampling(filepath.Join(dir, "missing.ninfer")) != nil {
		t.Error("missing file")
	}
}

func TestFloat32Value(t *testing.T) {
	for in, want := range map[float64]float64{0.949999988079071: 0.95, float64(float32(0.1)): 0.1, 0.95: 0.95, 1: 1, 0: 0, -0.5: -0.5, 1e300: 1e300} {
		if got := memopts.Float32Value(in); got != want {
			t.Errorf("%v -> %v, want %v", in, got, want)
		}
	}
}

// Stage 34.3: ninfer's ranges; values outside them are warnings (§3.6).
func TestSamplingRanges(t *testing.T) {
	for _, c := range []struct {
		k  string
		v  any
		ok bool
	}{
		{"temperature", 0, true}, {"temperature", 2.5, true}, {"temperature", -0.1, false}, {"temperature", "hot", false},
		{"top-p", 0, true}, {"top-p", 1, true}, {"top-p", 1.01, false},
		{"top-k", 0, true}, {"top-k", 64, true}, {"top-k", 65, false}, {"top-k", -1, false}, {"top-k", 1.5, false},
		{"min-p", 0, true}, {"min-p", 1, true}, {"min-p", 2, false},
		{"presence-penalty", -2, true}, {"frequency-penalty", 1.5, true}, {"seed", 7, true}, {"seed", 1.5, false},
		{"repetition-penalty", 0, true}, {"penalty-last-n", -5, true}, // Basalt's: free options here
	} {
		if got := memopts.Validate(map[string]any{c.k: c.v}, ""); (len(got) == 0) != c.ok {
			t.Errorf("%s = %v: %q", c.k, c.v, got)
		}
	}
}
