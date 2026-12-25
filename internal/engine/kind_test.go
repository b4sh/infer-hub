package engine

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"infer-hub/internal/basalt"
	"infer-hub/internal/config"
	"infer-hub/internal/launch"
	"infer-hub/internal/llamacpp"
	"infer-hub/internal/memopts"
	"infer-hub/internal/memopts/memtest"
)

func kind(b bool) *bool { return &b }

// fields lists the entries of a section as "Group: key key | Group: …" (no group: only the keys).
func fields(entries []memopts.Entry, section string) string {
	var out []string
	last := "\x00"
	for _, e := range entries {
		if e.Section != section {
			continue
		}
		if e.Group != last {
			last = e.Group
			g := ""
			if e.Group != "" {
				g = e.Group + ":"
			}
			out = append(out, g)
		}
		out[len(out)-1] += " " + e.Key
	}
	return strings.TrimSpace(strings.Join(out, " | "))
}

// Stage 40.2: the exact fields of the table in SPEC Stage 40, per engine and kind of model.
func TestFieldsPerKind(t *testing.T) {
	const (
		ninferKV    = "KV cache: kv-dtype kv-headroom-mib max-concurrency"
		ninferRest  = "Drafter: spec draft-tokens | Images: vision-residency | Reserves and caches: host-cache-mib cuda-graph"
		ninferMoE   = "expert-residency expert-host-mib expert-cache-mib"
		basaltRest  = "Images: vision | Reserves and caches: vram-reserve-mib ram-reserve-mib checkpoint-pool-mib conversation-cache-mib conversation-cache-disk-mib"
		llamaRest   = "KV cache: cache-type-k cache-type-v flash-attn kv-offload parallel | Drafter: model-draft spec-type n-gpu-layers-draft | Images: mmproj mmproj-offload | Reserves and caches: ubatch-size cache-ram"
		ninferBehav = "model-id default-reasoning-effort reasoning-loop"
	)
	for _, c := range []struct {
		name     string
		e        Engine
		family   string
		moe      *bool
		server   string
		behavior string
	}{
		{"ninfer flashnext MoE", Ninfer, "flashnext", kind(true),
			"Weights: " + ninferMoE + " ngram-table ngram-residency ngram-ram-mib | KV cache: kv-dtype kv-resident kv-headroom-mib max-concurrency | " + ninferRest,
			ninferBehav + " expert-route-bias"},
		{"ninfer qwen35core dense", Ninfer, "qwen35core", kind(false), "Weights: embedding-residency | " + ninferKV + " | " + ninferRest, ninferBehav},
		{"ninfer inkling2 MoE", Ninfer, "inkling2", kind(true), "Weights: " + ninferMoE + " | " + ninferKV + " | " + ninferRest, ninferBehav + " expert-route-bias"},
		{"ninfer museglimmer dense", Ninfer, "museglimmer", kind(false), "Weights: embedding-residency | " + ninferKV + " | " + ninferRest, ninferBehav},
		{"ninfer no family dense", Ninfer, "", kind(false), "Weights: embedding-residency | " + ninferKV + " | " + ninferRest, ninferBehav},
		{"ninfer unknown", Ninfer, "qwen35core", nil, "Weights: " + ninferMoE + " embedding-residency | " + ninferKV + " | " + ninferRest, ninferBehav + " expert-route-bias"},
		{"basalt qwen4exp MoE", Basalt, "qwen4exp", kind(true),
			"Weights: resident-budget-gib ple-io | KV cache: kv kv-resident max-running | Drafter: spec drafter | " + basaltRest, "reasoning-effort"},
		{"basalt gemma4 MoE", Basalt, "gemma4", kind(true), "Weights: resident-budget-gib | KV cache: kv max-running | Drafter: spec | " + basaltRest, "reasoning-effort"},
		{"basalt museglimmer dense", Basalt, "museglimmer", kind(false), "KV cache: kv max-running | Drafter: spec | " + basaltRest, "reasoning-effort"},
		{"basalt qwen35 dense", Basalt, "qwen35", kind(false), "KV cache: kv kv-resident max-running | Drafter: spec | " + basaltRest, "reasoning-effort"},
		{"basalt qwen35moe", Basalt, "qwen35moe", kind(true), "Weights: resident-budget-gib | KV cache: kv kv-resident max-running | Drafter: spec | " + basaltRest, "reasoning-effort"},
		{"basalt unknown", Basalt, "", nil, "Weights: resident-budget-gib | KV cache: kv max-running | Drafter: spec | " + basaltRest, "reasoning-effort"},
		{"llama.cpp MoE", Llama, "qwen3moe", kind(true), "Weights: n-gpu-layers fit fit-target n-cpu-moe moe-cache-mib load-mode | " + llamaRest, "jinja reasoning-budget"},
		{"llama.cpp dense", Llama, "muse-glimmer", kind(false), "Weights: n-gpu-layers fit fit-target n-cpu-ffn load-mode | " + llamaRest, "jinja reasoning-budget"},
		{"llama.cpp unknown", Llama, "", nil, "Weights: n-gpu-layers fit fit-target n-cpu-moe moe-cache-mib n-cpu-ffn load-mode | " + llamaRest, "jinja reasoning-budget"},
	} {
		es := memopts.ForKind(c.e.Catalog(c.family), c.moe)
		if got := fields(es, memopts.SectionServer); got != c.server {
			t.Errorf("%s server options:\n got %s\nwant %s", c.name, got, c.server)
		}
		if got := fields(es, memopts.SectionBehavior); got != c.behavior {
			t.Errorf("%s model behavior: got %q, want %q", c.name, got, c.behavior)
		}
		if n := len(strings.Fields(fields(es, memopts.SectionSampling))); n != map[string]int{"ninfer": 7, "basalt": 9, "llamacpp": 9}[c.e.Name()] {
			t.Errorf("%s: %d sampling fields", c.name, n)
		}
		for _, e := range es {
			if c.moe != nil && !*c.moe && e.Section != "" && strings.Contains(strings.ToLower(e.Help), "expert") {
				t.Errorf("%s: the help of %s names experts: %s", c.name, e.Key, e.Help)
			}
			if e.Section != "" && e.Help == "" {
				t.Errorf("%s: %s has no help", c.name, e.Key)
			}
		}
	}
}

// Stage 40.2: ranges and types of the new entries.
func TestNewEntries(t *testing.T) {
	for _, c := range []struct {
		e      Engine
		family string
		key    string
		good   []any
		bad    []any
	}{
		{Basalt, "qwen4exp", "kv-resident", []any{0, 20480}, []any{-1, "all"}},
		{Basalt, "qwen4exp", "ple-io", []any{"direct", "ram"}, []any{"mem", true}},
		{Basalt, "gemma4", "conversation-cache-mib", []any{0, 4096}, []any{-1, 1.5}},
		{Basalt, "gemma4", "conversation-cache-disk-mib", []any{0, 32768}, []any{-1, "x"}},
		{Ninfer, "qwen35core", "kv-headroom-mib", []any{0, 2048}, []any{-1}},
		{Ninfer, "qwen35core", "embedding-residency", []any{"auto", "device", "host"}, []any{"disk"}},
		{Ninfer, "", "embedding-residency", []any{"auto", "device", "host"}, []any{"disk"}},
		{Ninfer, "qwen35core", "max-concurrency", []any{1, 64, "auto"}, []any{0, 65, "x"}},
		{Llama, "", "ubatch-size", []any{1, 2048}, []any{0, "auto"}},
		{Llama, "", "load-mode", []any{"auto", "none", "mmap", "mlock", "mmap+mlock", "dio"}, []any{"ram"}},
		{Llama, "", "kv-offload", []any{true, false}, []any{"on"}},
		{Llama, "", "cache-ram", []any{-1, 0, 8192}, []any{-2}},
		{Llama, "", "n-cpu-moe", []any{0, 48}, []any{-1}},
		{Llama, "", "moe-cache-mib", []any{0, 4096}, []any{-1}},
		{Llama, "", "n-cpu-ffn", []any{0, 48}, []any{-1}},
	} {
		var entry *memopts.Entry
		for _, x := range c.e.Catalog(c.family) {
			if x.Key == c.key {
				entry = &x
			}
		}
		if entry == nil || entry.Default == "" {
			t.Errorf("%s %s: %+v", c.e.Name(), c.key, entry)
			continue
		}
		for _, v := range c.good {
			if m := memopts.CheckValue(entry, v, c.family); m != "" {
				t.Errorf("%s %s = %v: %s", c.e.Name(), c.key, v, m)
			}
		}
		for _, v := range c.bad {
			if m := memopts.CheckValue(entry, v, c.family); m == "" {
				t.Errorf("%s %s = %v accepted", c.e.Name(), c.key, v)
			}
		}
	}
}

// Stage 40.3: an option for the other kind of model warns once and is still written as given.
func TestKindWarnings(t *testing.T) {
	models := kindModels(t)
	if err := os.WriteFile(filepath.Join(models, "muse.ninfer"), memtest.File4(memtest.MuseModel, ""), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		model  string
		opts   map[string]any
		want   []string // the whole list
		launch []string // substrings of the launch file
	}{
		{"nd.ninfer", map[string]any{"expert-host-mib": 1024, "expert-route-bias": 7}, []string{
			"expert-host-mib is only for MoE models; this model is dense", "expert-route-bias is only for MoE models; this model is dense"},
			[]string{"expert-host-mib = 1024", "expert-route-bias = 7"}},
		// Stage 42.3: a format v4 file
		{"muse.ninfer", map[string]any{"expert-residency": "host"}, []string{"expert-residency is only for MoE models; this model is dense"}, []string{"expert-residency = host"}},
		{"muse.ninfer", map[string]any{"embedding-residency": "host", "spec": "dflash2"}, nil, []string{"embedding-residency = host"}},
		{"nm.ninfer", map[string]any{"expert-residency": "host", "expert-host-mib": 1024}, nil, []string{"expert-host-mib = 1024"}},
		{"nu.ninfer", map[string]any{"expert-residency": "disk"}, nil, []string{"expert-residency = disk"}},
		{"bd.basalt", map[string]any{"resident-budget-gib": 4, "engine.temperature": 1}, []string{"resident-budget-gib is only for MoE models; this model is dense"},
			[]string{`"resident-budget-gib": 4`}},
		{"bm.basalt", map[string]any{"resident-budget-gib": 4, "ple-io": "ram"}, nil, []string{`"ple-io": "ram"`}},
		{"bu.basalt", map[string]any{"resident-budget-gib": 4}, nil, []string{`"resident-budget-gib": 4`}},
		// an unreadable file: no family warnings either, values are still checked
		{"bu.basalt", map[string]any{"ple-io": "ram", "kv-resident": 20480, "drafter": "dflash2"}, nil, []string{`"ple-io": "ram"`, `"kv-resident": 20480`}},
		{"bu.basalt", map[string]any{"ple-io": "mem", "drafter": "x"}, []string{"drafter must be one of dflash2, mtp", "ple-io must be one of direct, ram"}, nil},
		{"bu.basalt", map[string]any{"server.kv-resident": 1}, []string{`kv-resident is not a server option: Basalt refuses it in "server"; use kv-resident`}, nil},
		{"bd.basalt", map[string]any{"kv-resident": 20480}, []string{"kv-resident is only for qwen4exp or qwen35 or qwen35moe models"}, []string{`"kv-resident": 20480`}},
		{"nu.ninfer", map[string]any{"kv-resident": "all"}, nil, []string{"kv-resident = all"}},
		{"ld.gguf", map[string]any{"n-cpu-moe": 4, "moe-cache-mib": 512, "n-cpu-ffn": 4}, []string{
			"moe-cache-mib is only for MoE models; this model is dense", "n-cpu-moe is only for MoE models; this model is dense"},
			[]string{"--n-cpu-moe\n4\n", "--moe-cache-mib\n512\n"}},
		{"lm.gguf", map[string]any{"n-cpu-moe": 4, "n-cpu-ffn": 4}, []string{"n-cpu-ffn is only for dense models; this model is MoE"}, []string{"--n-cpu-ffn\n4\n"}},
		{"lu.gguf", map[string]any{"n-cpu-moe": 4, "n-cpu-ffn": 4}, nil, []string{"--n-cpu-moe\n4\n"}},
	} {
		p := config.NewProfile("p", c.model)
		p.Options = c.opts
		e := ForProfile(&p)
		if err := e.Validate(&p); err != nil {
			t.Errorf("%s %v: error %v", c.model, c.opts, err)
		}
		if got := e.Warnings(&p, models); strings.Join(got, "\n") != strings.Join(c.want, "\n") {
			t.Errorf("%s %v:\n got %q\nwant %q", c.model, c.opts, got, c.want)
		}
		l, err := e.Build(launchInput(&p, models))
		if err != nil {
			t.Fatal(err)
		}
		for _, w := range c.launch {
			if !strings.Contains(l.Ini, w) {
				t.Errorf("%s: no %q in\n%s", c.model, w, l.Ini)
			}
		}
	}
	// ModelCatalog reads the kind from the file
	has := func(model, key string) bool {
		for _, x := range ModelCatalog(ForModel(model), filepath.Join(models, model)) {
			if x.Key == key {
				return true
			}
		}
		return false
	}
	if has("bd.basalt", "resident-budget-gib") || !has("bm.basalt", "resident-budget-gib") || !has("bu.basalt", "resident-budget-gib") {
		t.Error("ModelCatalog does not follow the model's kind")
	}
}

// kindModels writes one MoE (…m), dense (…d) and unreadable (…u) model file per engine.
func kindModels(t *testing.T) string {
	t.Helper()
	m := t.TempDir()
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	check(basalt.WriteTestPackKV(filepath.Join(m, "bm.basalt"), "BM", map[string]any{"general.architecture": "qwen4exp", "qwen4exp.expert_count": 256}))
	check(basalt.WriteTestPackKV(filepath.Join(m, "bd.basalt"), "BD", map[string]any{"general.architecture": "museglimmer"}))
	check(llamacpp.NewGGUF().Str("general.architecture", "qwen3moe").U32("qwen3moe.expert_count", 128).Write(filepath.Join(m, "lm.gguf")))
	check(llamacpp.WriteTestGGUF(filepath.Join(m, "ld.gguf"), "llama", "LD"))
	check(llamacpp.WriteTestGGUF(filepath.Join(m, "lu.gguf"), "", "LU"))
	memtest.Write(t, m, "nm.ninfer", `{"components":{"text":{"config":{"model_type":"qwen3_5_moe_text","num_experts":256}}}}`)
	memtest.Write(t, m, "nd.ninfer", `{"components":{"text":{"config":{"model_type":"qwen3_5_text","intermediate_size":17408}}}}`)
	for _, f := range []string{"bu.basalt", "nu.ninfer"} {
		check(os.WriteFile(filepath.Join(m, f), []byte("junk"), 0o644))
	}
	return m
}

func launchInput(p *config.Profile, models string) launch.Input {
	return launch.Input{Profile: p, ModelsDir: models, Version: "0", Now: time.Unix(0, 0).UTC(), Port: 8081}
}
