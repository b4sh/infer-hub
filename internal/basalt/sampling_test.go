package basalt

import (
	"encoding/json"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"infer-hub/internal/config"
	"infer-hub/internal/launch"
)

// Stage 34.2: general.sampling.* of a pack.
func TestSampling(t *testing.T) {
	type vals = map[string]float64
	f32 := func(v float32) float64 { return float64(v) }
	for name, c := range map[string]struct {
		kv   map[string]any
		want vals
	}{
		"all": {map[string]any{"temp": f32(0.7), "top_p": f32(0.95), "top_k": 20, "min_p": f32(0.05), "penalty_repeat": f32(1.1), "penalty_last_n": 256},
			vals{"temperature": 0.7, "top-p": 0.95, "top-k": 20, "min-p": 0.05, "repetition-penalty": 1.1, "penalty-last-n": 256}},
		"some":       {map[string]any{"temp": 1.0}, vals{"temperature": 1}},
		"top_k 0":    {map[string]any{"temp": 0, "top_k": 0}, vals{"temperature": 0}},
		"none":       {nil, nil},
		"bad values": {map[string]any{"temp": "1", "top_p": nil, "top_k": []int{1}}, nil},
	} {
		kv := map[string]any{"general.architecture": "qwen4exp"}
		for k, v := range c.kv {
			kv["general.sampling."+k] = v
		}
		p := filepath.Join(t.TempDir(), "m.basalt")
		if err := WriteTestPackKV(p, "m", kv); err != nil {
			t.Fatal(err)
		}
		if got := Sampling(p); !reflect.DeepEqual(got, c.want) {
			t.Errorf("%s: %v, want %v", name, got, c.want)
		}
	}
	if Sampling(filepath.Join(t.TempDir(), "missing.basalt")) != nil {
		t.Error("missing file")
	}
}

// Stage 34.3: the options go in the model entry; Basalt applies the file's values itself, so an
// unchanged profile writes none.
func TestSamplingLaunch(t *testing.T) {
	dir := t.TempDir()
	if err := WriteTestPackKV(filepath.Join(dir, "m.basalt"), "m", map[string]any{"general.architecture": "qwen4exp", "general.sampling.temp": 1.0}); err != nil {
		t.Fatal(err)
	}
	build := func(opts map[string]any) (entry, eng map[string]any, text string) {
		p := config.DefaultProfile("p", "m.basalt")
		p.Options = opts
		l, err := Build(launch.Input{Profile: &p, ModelsDir: dir, Port: 8091})
		if err != nil {
			t.Fatal(err)
		}
		var d struct {
			Models []map[string]any
			Engine map[string]any
		}
		if err := json.Unmarshal([]byte(l.Ini), &d); err != nil {
			t.Fatal(err)
		}
		return d.Models[0], d.Engine, l.Ini
	}
	if _, _, text := build(map[string]any{"max-context": 4096}); strings.Contains(text, "temperature") {
		t.Errorf("unchanged profile writes the model's value:\n%s", text)
	}
	opts := map[string]any{"temperature": 0.6, "top-p": 0.9, "top-k": -1, "min-p": 0.1, "presence-penalty": 1, "frequency-penalty": 1,
		"repetition-penalty": 1.1, "penalty-last-n": 128, "seed": 7}
	entry, eng, _ := build(opts)
	for k, v := range opts {
		want, _ := json.Marshal(v)
		if got, _ := json.Marshal(entry[k]); string(got) != string(want) {
			t.Errorf("entry %s = %s, want %s", k, got, want)
		}
		if _, ok := eng[k]; ok {
			t.Errorf("%s in engine", k)
		}
	}
	if w := Warnings(opts, "qwen4exp"); len(w) != 0 {
		t.Errorf("warnings %q", w)
	}
}

func TestSamplingRanges(t *testing.T) {
	for _, c := range []struct {
		k    string
		v    any
		want string
	}{
		{"temperature", 0, ""}, {"temperature", -1, "must be >= 0"},
		{"top-p", 1, ""}, {"top-p", 0.01, ""}, {"top-p", 0, "must be > 0 and <= 1"}, {"top-p", 1.1, "must be > 0 and <= 1"},
		{"top-k", -1, ""}, {"top-k", 200, ""}, {"top-k", -2, "must be >= -1"},
		{"repetition-penalty", 1, ""}, {"repetition-penalty", 0, "must be > 0"},
		{"penalty-last-n", 0, ""}, {"penalty-last-n", 4096, ""}, {"penalty-last-n", 4097, "must be 0..4096"},
	} {
		w := Warnings(map[string]any{c.k: c.v}, "gemma4")
		if (c.want == "") != (len(w) == 0) || (c.want != "" && !strings.HasSuffix(w[0], c.want)) {
			t.Errorf("%s = %v: %q, want %q", c.k, c.v, w, c.want)
		}
	}
}
