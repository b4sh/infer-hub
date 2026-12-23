package llamacpp

import (
	"path/filepath"
	"reflect"
	"testing"
)

// Stage 34.4: general.sampling.* of a GGUF, under llama.cpp's option names.
func TestSampling(t *testing.T) {
	base := func() *GGUFBuilder { return NewGGUF().Str("general.architecture", "muse-glimmer") }
	for name, c := range map[string]struct {
		b    *GGUFBuilder
		want map[string]float64
	}{
		"all": {base().F32("general.sampling.temp", 0.7).F32("general.sampling.top_p", 0.95).U32("general.sampling.top_k", 0).
			F32("general.sampling.min_p", 0.05).F32("general.sampling.penalty_repeat", 1.1).U32("general.sampling.penalty_last_n", 128),
			map[string]float64{"temp": 0.7, "top-p": 0.95, "top-k": 0, "min-p": 0.05, "repeat-penalty": 1.1, "repeat-last-n": 128}},
		"none":     {base(), nil},
		"a string": {base().Str("general.sampling.temp", "1"), nil},
	} {
		p := filepath.Join(t.TempDir(), "m.gguf")
		if err := c.b.Write(p); err != nil {
			t.Fatal(err)
		}
		if got := Sampling(p); !reflect.DeepEqual(got, c.want) {
			t.Errorf("%s: %v, want %v", name, got, c.want)
		}
	}
	if Sampling(filepath.Join(t.TempDir(), "missing.gguf")) != nil {
		t.Error("missing file")
	}
}
