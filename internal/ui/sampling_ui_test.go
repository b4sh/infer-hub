package ui

import (
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"infer-hub/internal/app"
	"infer-hub/internal/basalt"
	"infer-hub/internal/llamacpp"
	"infer-hub/internal/memopts/memtest"
)

// Stage 34.4: the catalog response has the model file's own sampling values, under the engine's
// option names, and every sampling field of the page has its entry.
func TestSamplingCatalogAPI(t *testing.T) {
	e := newEnv(t, true)
	dir := e.app.Settings().ModelsDir
	if err := basalt.WriteTestPackKV(filepath.Join(dir, "Q.basalt"), "Q", map[string]any{"general.architecture": "qwen4exp",
		"general.sampling.temp": 1.0, "general.sampling.top_p": 0.949999988079071, "general.sampling.top_k": 20}); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "S.ninfer"), memtest.WithGenerationConfig(`{"temperature":0.7,"top_k":20}`, 0), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := llamacpp.NewGGUF().Str("general.architecture", "muse-glimmer").F32("general.sampling.temp", 0.6).Write(filepath.Join(dir, "L.gguf")); err != nil {
		t.Fatal(err)
	}
	if err := llamacpp.WriteTestGGUF(filepath.Join(dir, "N.gguf"), "muse-glimmer", "N"); err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		model string
		want  map[string]float64
		keys  []string
	}{
		{"Q.basalt", map[string]float64{"temperature": 1, "top-p": 0.95, "top-k": 20}, []string{"temperature", "repetition-penalty", "penalty-last-n", "seed"}},
		{"S.ninfer", map[string]float64{"temperature": 0.7, "top-k": 20}, []string{"temperature", "min-p", "seed"}},
		{"L.gguf", map[string]float64{"temp": 0.6}, []string{"temp", "repeat-penalty", "seed"}},
		{"N.gguf", nil, []string{"temp"}}, // no values: the page shows the engine's defaults
		{"m.ninfer", nil, []string{"temperature"}},
		{"missing.basalt", nil, []string{"temperature"}},
	} {
		var got app.OptionsCatalog
		e.do(t, "GET", "/api/options/catalog?model="+c.model, "").json(t, &got)
		if !reflect.DeepEqual(got.Sampling, c.want) {
			t.Errorf("%s: %v, want %v", c.model, got.Sampling, c.want)
		}
		have := map[string]bool{}
		for _, x := range got.Entries {
			have[x.Key] = true
		}
		for _, k := range c.keys {
			if !have[k] {
				t.Errorf("%s: no entry %q", c.model, k)
			}
		}
	}

	// the launch file runs ninfer with the values the editor shows
	var pv app.Preview
	e.do(t, "POST", "/api/preview", `{"id":"s","model":"S.ninfer","options":{"top-k":5}}`).json(t, &pv)
	if !pv.OK || !strings.Contains(pv.Ini, "top-k = 5\ntemperature = 0.7\n") {
		t.Fatalf("%+v", pv)
	}
}

func TestSamplingPage(t *testing.T) {
	e := newEnv(t, false)
	page := string(e.do(t, "GET", "/", "").body)
	server, samp, free := strings.Index(page, `id="mem-options"`), strings.Index(page, `<details id="sampling-card">`), strings.Index(page, `id="free-options"`)
	if server < 0 || samp < server || free < samp {
		t.Fatalf("order: server options %d, sampling %d, custom options %d", server, samp, free)
	}
	js := string(e.do(t, "GET", "/app.js", "").body)
	for _, s := range []string{
		`if (id !== S.selectedId) $("sampling-card").open = false`,
		"if (f && ChatLib.samplingChanged(f.value, S.catalog.sampling[e.key])) set(e.key, f.value, ChatLib.typedNumber)",
		"await refreshCatalog()", "then(newModelsBanner).then(refreshCatalog)", "S.catalog.model = null",
		"ChatLib.samplingSummary(fields)", "a value sent by the client wins",
	} {
		if !strings.Contains(js, s) {
			t.Errorf("app.js has no %q", s)
		}
	}
}
