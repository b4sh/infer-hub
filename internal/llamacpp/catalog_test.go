package llamacpp

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestCatalog(t *testing.T) {
	c := Catalog("muse-glimmer")
	keys := map[string]bool{}
	for _, e := range c {
		keys[e.Key] = true
		if e.Help == "" {
			t.Errorf("%s: no help", e.Key)
		}
	}
	for _, k := range []string{"ctx-size", "n-gpu-layers", "fit", "fit-target", "cache-type-k", "cache-type-v", "flash-attn",
		"parallel", "mmproj", "mmproj-offload", "model-draft", "spec-type", "n-gpu-layers-draft", "jinja", "reasoning-budget",
		"temp", "top-p", "top-k", "min-p", "presence-penalty", "frequency-penalty", "repeat-penalty", "repeat-last-n", "seed"} {
		if !keys[k] {
			t.Errorf("%s missing", k)
		}
	}
	c[0].Help = "changed"
	if Catalog("")[0].Help == "changed" {
		t.Error("Catalog returns the shared entries")
	}
}

func warn(opts map[string]any) string {
	return strings.Join(Warnings(opts, `C:\models`, `C:\models\Muse\m.gguf`), "; ")
}

func TestWarnings(t *testing.T) {
	// the default profile and good values: none
	good := map[string]any{"ctx-size": json.Number("32768"), "n-gpu-layers": "auto", "fit": "on", "flash-attn": "on",
		"cache-type-k": "q8_0", "cache-type-v": "f8_e4m3", "parallel": 1, "jinja": true, "mmproj": `Muse\mmproj.gguf`,
		"mmproj-offload": false, "model-draft": `C:\models\Muse\dflash.gguf`, "spec-type": "draft-dflash2",
		"n-gpu-layers-draft": "all", "reasoning-budget": -1, "temp": 0.7, "top-p": 1, "top-k": 0, "min-p": 0,
		"repeat-last-n": -1, "seed": 42, "fit-target": 2048}
	if w := warn(good); w != "" {
		t.Fatalf("good: %s", w)
	}
	for _, c := range []struct {
		opts map[string]any
		want string
	}{
		{map[string]any{"no-mmap": true}, "no-mmap is not in the runner's catalog: passed to llama-server as --no-mmap"},
		{map[string]any{"Bogus_Flag": 1}, "bogus-flag is not in the runner's catalog"},
		{map[string]any{"cache-type-k": "q3"}, "cache-type-k must be one of f16, bf16"},
		{map[string]any{"fit": "yes"}, "fit must be one of on, off"},
		{map[string]any{"n-gpu-layers": "most"}, "n-gpu-layers must be a number or auto or all"},
		{map[string]any{"n-gpu-layers": -2}, "n-gpu-layers must be >= 0"},
		{map[string]any{"parallel": 100}, "parallel must be 1..64"},
		{map[string]any{"ctx-size": 1.5}, "ctx-size must be an integer"},
		{map[string]any{"top-p": 2}, "top-p must be 0..1"},
		{map[string]any{"jinja": "yes"}, "jinja must be true or false"},
		{map[string]any{"spec-type": "draft-dflash3"}, "spec-type draft-dflash3 is not one of"},
		{map[string]any{"spec-type": "draft-dflash"}, "spec-type draft-dflash needs model-draft"},
		{map[string]any{"spec-type": "ngram-mod,draft-mtp"}, "needs model-draft"},
		{map[string]any{"model-draft": `Muse\d.gguf`}, "model-draft is set but spec-type is not a draft-* type"},
		{map[string]any{"mmproj": `Other\mmproj.gguf`}, `mmproj Other\mmproj.gguf is not in the model's folder`},
		{map[string]any{"mmproj": `D:\x\mmproj.gguf`}, "is not in the model's folder"},
		{map[string]any{"model-draft": `Other\d.gguf`, "spec-type": "draft-dflash"}, "model-draft Other\\d.gguf is not in the model's folder"},
	} {
		if w := warn(c.opts); !strings.Contains(w, c.want) {
			t.Errorf("%v: %q, want %q", c.opts, w, c.want)
		}
		if err := Validate(profile(`Muse\m.gguf`, c.opts), `C:\models`); err != nil {
			t.Errorf("%v: a warning is an error: %v", c.opts, err)
		}
	}
	// ngram spec types need no drafter; reserved names are errors, not warnings
	if w := warn(map[string]any{"spec-type": "ngram-mod", "port": 1}); w != "" {
		t.Errorf("ngram: %s", w)
	}
	// the same folder in another case is fine
	if w := warn(map[string]any{"mmproj": `muse\MMPROJ.gguf`}); w != "" {
		t.Error(w)
	}
	// a verbosity below info hides the lines the runner reads (review of Stage 36)
	for _, v := range []any{0, 2, "1", json.Number("2")} {
		if w := warn(map[string]any{"verbosity": v}); !strings.Contains(w, "hides llama-server's info lines") {
			t.Errorf("verbosity %v: %q", v, w)
		}
	}
	for _, v := range []any{3, 4, "5"} {
		if w := warn(map[string]any{"log-verbosity": v}); strings.Contains(w, "hides") {
			t.Errorf("log-verbosity %v: %q", v, w)
		}
	}
}

// Review of Stage 36 (real server): a drafter with fit on needs a set ctx-size.
func TestWarningDrafterWithoutContext(t *testing.T) {
	d := map[string]any{"model-draft": `Muse\dflash.gguf`, "spec-type": "draft-dflash"}
	if w := warn(d); !strings.Contains(w, "fit does not measure the drafter") {
		t.Errorf("fit on: %q", w)
	}
	for _, extra := range []map[string]any{{"ctx-size": 32768}, {"--CTX_SIZE": 32768}, {"fit": "off"}} {
		o := map[string]any{}
		for k, v := range d {
			o[k] = v
		}
		for k, v := range extra {
			o[k] = v
		}
		if w := warn(o); strings.Contains(w, "fit does not measure") {
			t.Errorf("%v: %q", extra, w)
		}
	}
}

// Review of Stage 36: options that would hide the log or change its lines are refused.
func TestLogOptionsReserved(t *testing.T) {
	for _, k := range []string{"log-disable", "--log-file", "log_prefix", "log-timestamps", "LOG-COLORS",
		"no-log-prefix", "--no-log-timestamps", "log-jsonl", "no-log-jsonl", "no-host"} {
		probs := Problems(map[string]any{k: true})
		if len(probs) != 1 || !(strings.Contains(probs[0], "log") || strings.Contains(probs[0], "launcher")) {
			t.Errorf("%s: %v", k, probs)
		}
	}
	// a no- form of an option that is not reserved stays free
	if probs := Problems(map[string]any{"no-mmap": true, "no-warmup": true}); len(probs) != 0 {
		t.Errorf("%v", probs)
	}
}
