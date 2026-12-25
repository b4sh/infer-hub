package engine

import (
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"infer-hub/internal/basalt"
	"infer-hub/internal/config"
	"infer-hub/internal/llamacpp"
	"infer-hub/internal/memopts/memtest"
)

type opts = map[string]any

func prof(model string, o opts) *config.Profile {
	p := config.NewProfile("p", model)
	p.Options = o
	return &p
}

func pack(t *testing.T, dir, name string, kv opts) {
	t.Helper()
	kv["general.architecture"] = "museglimmer"
	if err := basalt.WriteTestPackKV(filepath.Join(dir, name), "M", kv); err != nil {
		t.Fatal(err)
	}
}

func checkPlan(t *testing.T, what string, got TunePlan, probe, save opts, spec string) {
	t.Helper()
	if !reflect.DeepEqual(got.Probe, probe) || !reflect.DeepEqual(got.Save, save) || got.Spec != spec {
		t.Errorf("%s:\n probe %v\n want  %v\n save %v\n want %v\n spec %q, want %q", what, got.Probe, probe, got.Save, save, got.Spec, spec)
	}
}

// Stage 41.3: ninfer's probes get the options they got before the engine side existed.
func TestTunePlanNinfer(t *testing.T) {
	const qwen = "swift-1.5-qwen3.8-27b-gsq-rco-iq3s.ninfer"
	for _, c := range []struct {
		model string
		o     opts
		r     TuneRequest
		probe opts
		save  opts
		spec  string
	}{
		{"x.ninfer", opts{"spec": "dspark", "max-context": 8192}, TuneRequest{}, opts{"spec": "dspark", "max-context": 8192}, opts{"spec": "dspark"}, "dspark"},
		{"x.ninfer", opts{"kv-dtype": "int8"}, TuneRequest{}, opts{"kv-dtype": "int8"}, opts{}, ""},
		{"x.ninfer", opts{}, TuneRequest{Target: TargetFast}, opts{"spec": "dspark"}, opts{"spec": "dspark"}, "dspark"},
		{"x.ninfer", opts{"spec": "none"}, TuneRequest{Target: TargetFast}, opts{"spec": "dspark"}, opts{"spec": "dspark"}, "dspark"},
		{"x.ninfer", opts{"spec": "mtp", "draft-tokens": 5}, TuneRequest{Target: TargetFast}, opts{"spec": "mtp", "draft-tokens": 5}, opts{"spec": "mtp"}, "mtp"},
		{qwen, opts{}, TuneRequest{Target: TargetFast}, opts{"spec": "mtp", "draft-tokens": 3}, opts{"spec": "mtp", "draft-tokens": 3}, "mtp"},
		{qwen, opts{"spec": "none"}, TuneRequest{Target: TargetFast}, opts{"spec": "mtp", "draft-tokens": 3}, opts{"spec": "mtp", "draft-tokens": 3}, "mtp"},
		{"Inkling-2-Mini.ninfer", opts{}, TuneRequest{Target: TargetFast}, opts{"spec": "dspark"}, opts{"spec": "dspark"}, "dspark"},
		{"x.ninfer", opts{"spec": "dspark"}, TuneRequest{Target: TargetMaxContext, Parallel: 2}, opts{"spec": "none", "max-concurrency": 2}, opts{"spec": "none", "max-concurrency": 2}, "none"},
		{"x.ninfer", opts{"spec": "dspark"}, TuneRequest{Target: TargetMaxContext, Spec: "mtp"}, opts{"spec": "mtp", "draft-tokens": 3}, opts{"spec": "mtp", "draft-tokens": 3}, "mtp"},
	} {
		got := Ninfer.TunePlan(prof(c.model, c.o), `C:\m`, c.r)
		checkPlan(t, c.model+" "+c.r.Target, got, c.probe, c.save, c.spec)
		if got.WarmUp || got.Slots != 1 || got.CtxTrain != 0 {
			t.Errorf("%+v", got)
		}
	}
	if i := Ninfer.TuneInfo(prof("missing.ninfer", opts{}), `C:\m`); i != (TuneInfo{Drafter: true}) {
		t.Errorf("%+v", i)
	}
}

// Stage 20.4: Flash-Next (Qwen4) has an MTP drafter, no DSpark one.
func TestDefaultSpecForFlashNext(t *testing.T) {
	dir := t.TempDir()
	q := memtest.Write(t, dir, "Model-X.ninfer", memtest.Qwen4Model(248320, 3, 8, false))
	if s, n := DefaultSpecFor(q), DraftTokensFor(q); s != "mtp" || n != 1 {
		t.Fatalf("%q %d", s, n)
	}
	if s := DefaultSpecFor(filepath.Join(dir, "Muse-Glimmer-1.5.ninfer")); s != "dflash2" { // Stage 42.3
		t.Fatalf("Muse Glimmer: %q", s)
	}
	other := filepath.Join(dir, "qwen3.8-27b.ninfer")
	if n := DraftTokensFor(other); n != DefaultMTPDraftTokens {
		t.Fatalf("draft tokens %d", n)
	}
}

func TestTunePlanBasalt(t *testing.T) {
	dir := t.TempDir()
	pack(t, dir, "d.basalt", opts{"museglimmer.context_length": 1048576, "museglimmer.nextn_predict_layers": 1})
	for _, c := range []struct {
		what  string
		o     opts
		r     TuneRequest
		probe opts
		save  opts
		spec  string
	}{
		{"keep", opts{"kv": "int8", "max-context": 32768, "spec": 8}, TuneRequest{}, opts{"kv": "int8", "spec": 8, "kv-pool": "full"}, opts{"max-context": nil}, "8"},
		{"keep, no spec, own pool", opts{"kv-pool": 300000}, TuneRequest{}, opts{"kv-pool": "full"}, opts{}, ""},
		{"max context", opts{"spec": 8, "max-running": 1}, TuneRequest{Target: TargetMaxContext, Parallel: 2}, opts{"spec": 0, "max-running": 2, "kv-pool": "full"}, opts{"spec": 0, "max-running": 2}, "0"},
		{"fast from 0", opts{"spec": 0}, TuneRequest{Target: TargetFast}, opts{"kv-pool": "full"}, opts{"spec": nil}, ""},
		{"fast keeps", opts{"spec": 16}, TuneRequest{Target: TargetFast}, opts{"spec": 16, "kv-pool": "full"}, opts{}, "16"},
		{"explicit", opts{}, TuneRequest{Spec: "4"}, opts{"spec": 4, "kv-pool": "full"}, opts{"spec": 4}, "4"},
		{"sections", opts{"engine.spec": 8, "entry.max-context": 8192, "engine.kv-pool": 5}, TuneRequest{Target: TargetMaxContext}, opts{"spec": 0, "kv-pool": "full"},
			opts{"engine.spec": nil, "spec": 0, "entry.max-context": nil}, "0"},
	} {
		got := Basalt.TunePlan(prof("d.basalt", c.o), dir, c.r)
		checkPlan(t, c.what, got, c.probe, c.save, c.spec)
		if got.WarmUp || got.Slots != 1 || got.CtxTrain != 1048576 {
			t.Errorf("%s: %+v", c.what, got)
		}
	}
}

func TestTunePlanLlama(t *testing.T) {
	dir := t.TempDir()
	gguf := func(name, arch string) {
		if err := llamacpp.NewGGUF().Str("general.architecture", arch).U32(arch+".context_length", 131072).Write(filepath.Join(dir, name)); err != nil {
			t.Fatal(err)
		}
	}
	gguf(`A\a.gguf`, "llama")
	gguf(`A\dflash-a.gguf`, "dflash")
	gguf(`B\b.gguf`, "llama")
	base := func(o opts) opts { // what every probe has
		o["fit"], o["n-gpu-layers"] = "off", "all"
		return o
	}
	draft := func(o opts) opts {
		o["model-draft"], o["spec-type"], o["n-gpu-layers-draft"] = `A\dflash-a.gguf`, "draft-dflash", "all"
		return base(o)
	}
	for _, c := range []struct {
		what, model string
		o           opts
		r           TuneRequest
		probe       opts
		save        opts
		spec        string
		slots       int
		image       bool
	}{
		{"keep, plain", `B\b.gguf`, opts{"ctx-size": 32768, "fit": "on", "n-gpu-layers": "auto", "parallel": 1}, TuneRequest{}, base(opts{"parallel": 1}), base(opts{}), "none", 1, false},
		{"fast takes the sidecar", `A\a.gguf`, opts{}, TuneRequest{Target: TargetFast}, draft(opts{}), draft(opts{}), "draft-dflash", 1, false},
		{"fast keeps the profile's", `A\a.gguf`, opts{"spec-type": "ngram-mod"}, TuneRequest{Target: TargetFast}, base(opts{"spec-type": "ngram-mod"}), base(opts{}), "ngram-mod", 1, false},
		{"max context", `A\a.gguf`, draft(opts{"parallel": 1}), TuneRequest{Target: TargetMaxContext, Parallel: 2}, base(opts{"parallel": 2}),
			base(opts{"parallel": 2, "model-draft": nil, "spec-type": nil, "n-gpu-layers-draft": nil}), "none", 2, false},
		{"unified KV", `B\b.gguf`, opts{"parallel": 4, "kv-unified": true}, TuneRequest{}, base(opts{"parallel": 4, "kv-unified": true}), base(opts{}), "none", 1, false},
		{"other spelling, mmproj", `B\b.gguf`, opts{"gpu-layers": 20, "mmproj": "v.gguf"}, TuneRequest{}, base(opts{"mmproj": "v.gguf"}), base(opts{"gpu-layers": nil}), "none", 1, true},
		{"mmproj on the CPU", `B\b.gguf`, opts{"mmproj": "v.gguf", "mmproj-offload": false}, TuneRequest{}, base(opts{"mmproj": "v.gguf", "mmproj-offload": false}), base(opts{}), "none", 1, false},
	} {
		got := Llama.TunePlan(prof(c.model, c.o), dir, c.r)
		checkPlan(t, c.what, got, c.probe, c.save, c.spec)
		if !got.WarmUp || got.WarmUpImage != c.image || got.Slots != c.slots || got.CtxTrain != 131072 {
			t.Errorf("%s: %+v", c.what, got)
		}
	}
	gguf(`C\c.gguf`, "llama")
	gguf(`C\dflash-a.gguf`, "dflash")
	gguf(`C\dflash-c.gguf`, "dflash")
	// several drafters: none is guessed, the profile picks (Stage 41.7)
	if got := Llama.TunePlan(prof(`C\c.gguf`, opts{}), dir, TuneRequest{Target: TargetFast}); got.Probe["model-draft"] != nil || got.Spec != "none" {
		t.Errorf("guessed a drafter: %v", got.Probe)
	}
	if i := Llama.TuneInfo(prof(`C\c.gguf`, opts{}), dir); i.Drafter || !strings.Contains(i.Note, "several drafters") {
		t.Errorf("several drafters: %+v", i)
	}
	picked := opts{"model-draft": `C\dflash-c.gguf`}
	if i := Llama.TuneInfo(prof(`C\c.gguf`, picked), dir); !i.Drafter || i.Note != "" {
		t.Errorf("picked drafter: %+v", i)
	}
	if got := Llama.TunePlan(prof(`C\c.gguf`, picked), dir, TuneRequest{Target: TargetFast}); got.Probe["model-draft"] != `C\dflash-c.gguf` || got.Spec != "draft-dflash" {
		t.Errorf("picked drafter: %v", got.Probe)
	}
	keys := filepath.Join(dir, "keys.txt")
	os.WriteFile(keys, []byte("# mine\r\n\r\nk3\r\nk4\r\n"), 0o644)
	for _, c := range []struct {
		o    opts
		want string
	}{{opts{}, ""}, {opts{"api-key": "k1,k2"}, "k1"}, {opts{"api-key-file": keys}, "k3"}, {opts{"api-key-file": keys + "x"}, ""}} {
		if got := Llama.TunePlan(prof(`B\b.gguf`, c.o), dir, TuneRequest{}); got.APIKey != c.want {
			t.Errorf("%v: key %q, want %q", c.o, got.APIKey, c.want)
		}
	}
	if got := Ninfer.TunePlan(prof("x.ninfer", opts{"api-key": "k"}), dir, TuneRequest{}); got.APIKey != "k" {
		t.Errorf("ninfer key %q", got.APIKey)
	}
	if !Llama.TuneInfo(prof(`A\a.gguf`, opts{}), dir).Drafter || Llama.TuneInfo(prof(`B\b.gguf`, opts{}), dir).Drafter {
		t.Error("drafter")
	}
	if n := Llama.TuneInfo(prof(`B\b.gguf`, opts{"fit": "on", "n-gpu-layers": "auto"}), dir).Note; !strings.Contains(n, "fit = on, n-gpu-layers = auto") {
		t.Errorf("note %q", n)
	}
	if n := Llama.TuneInfo(prof(`B\b.gguf`, opts{"fit": "off", "n-gpu-layers": "all"}), dir).Note; n != "" {
		t.Errorf("note %q", n)
	}
}

// Dense only on Basalt and llama.cpp, with the reason; the drafter by the pack.
func TestTuneInfoKinds(t *testing.T) {
	dir := t.TempDir()
	pack(t, dir, "dense.basalt", opts{})
	pack(t, dir, "moe.basalt", opts{"museglimmer.expert_count": 64})
	pack(t, dir, "mtp.basalt", opts{"museglimmer.nextn_predict_layers": 1})
	os.WriteFile(filepath.Join(dir, "junk.basalt"), []byte("x"), 0o644)
	os.WriteFile(filepath.Join(dir, "junk.gguf"), []byte("x"), 0o644)
	llamacpp.NewGGUF().Str("general.architecture", "llama").U32("llama.expert_count", 8).Write(filepath.Join(dir, "moe.gguf"))
	llamacpp.WriteTestGGUF(filepath.Join(dir, "dense.gguf"), "llama", "x")
	for model, want := range map[string]string{"dense.basalt": "", "mtp.basalt": "", "dense.gguf": "",
		"moe.basalt": "the experts take", "moe.gguf": "the experts take",
		"junk.basalt": "does not tell", "junk.gguf": "does not tell"} {
		i := ForModel(model).TuneInfo(prof(model, opts{}), dir)
		if (want == "") != (i.Why == "") || !strings.Contains(i.Why, want) {
			t.Errorf("%s: %+v", model, i)
		}
		if i.Drafter != (model == "mtp.basalt") {
			t.Errorf("%s: drafter %v", model, i.Drafter)
		}
	}
	if n := Basalt.TuneInfo(prof("dense.basalt", opts{"kv-pool": 5000}), dir).Note; !strings.Contains(n, "profile's 5000") {
		t.Errorf("note %q", n)
	}
}

func TestExtendsContext(t *testing.T) {
	for _, c := range []struct {
		e    Engine
		o    opts
		want bool
	}{
		{Ninfer, opts{"rope-yarn": true}, true}, {Ninfer, opts{}, false},
		{Basalt, opts{"engine.rope-scale": 2}, true}, {Basalt, opts{"rope-scale": 1}, false},
		{Llama, opts{"rope-freq-scale": "0.5"}, true}, {Llama, opts{"yarn-orig-ctx": 32768}, true}, {Llama, opts{"rope-freq-base": 10000}, false},
	} {
		if got := c.e.ExtendsContext(c.o); got != c.want {
			t.Errorf("%s %v: %v", c.e.Name(), c.o, got)
		}
	}
}
