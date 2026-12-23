package tuner

import (
	"bufio"
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"infer-hub/internal/basalt"
	"infer-hub/internal/config"
	"infer-hub/internal/llamacpp"
	"infer-hub/internal/testsrv"
)

// Stage 41.4: the tuner on fake Basalt and llama.cpp servers with a memory threshold.

func basaltSetup(t *testing.T, kv ...string) (*env, config.Profile) {
	t.Helper()
	e := setup(t, kv...)
	if err := basalt.WriteTestPackKV(filepath.Join(e.cfg.ModelsDir, "d.basalt"), "D", map[string]any{
		"general.architecture": "museglimmer", "museglimmer.context_length": 131072}); err != nil {
		t.Fatal(err)
	}
	p := config.NewProfile("b", "d.basalt")
	p.Options = map[string]any{"kv": "int8", "max-context": 32768, "spec": 8}
	return e, p
}

func llamaSetup(t *testing.T, kv ...string) (*env, config.Profile) {
	t.Helper()
	e := setup(t, kv...)
	b, err := os.ReadFile(testsrv.Exe())
	if err != nil {
		t.Fatal(err)
	}
	e.cfg.ServeExe = filepath.Join(t.TempDir(), "llama-server.exe")
	if err := os.WriteFile(e.cfg.ServeExe, b, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := llamacpp.NewGGUF().Str("general.architecture", "llama").U32("llama.context_length", 65536).
		Write(filepath.Join(e.cfg.ModelsDir, "l.gguf")); err != nil {
		t.Fatal(err)
	}
	p := config.NewProfile("l", "l.gguf")
	p.Options = map[string]any{"ctx-size": 32768, "fit": "on", "n-gpu-layers": "auto"}
	return e, p
}

func (e *env) raw(t *testing.T) []launchRec {
	t.Helper()
	f, err := os.Open(e.argsFile)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	var out []launchRec
	sc := bufio.NewScanner(f)
	sc.Buffer(nil, 1<<20)
	for sc.Scan() {
		var r launchRec
		if err := json.Unmarshal(sc.Bytes(), &r); err != nil {
			t.Fatal(err)
		}
		out = append(out, r)
	}
	return out
}

func TestBasaltRun(t *testing.T) {
	e, p := basaltSetup(t, "FAKE_FIT_CONTEXT=100000")
	r, err := Run(context.Background(), e.cfg, p, Options{Target: TargetMaxContext, MaxConcurrency: 2, Bench: &Bench{Enabled: true, Requests: 2}})
	if err != nil {
		t.Fatal(err)
	}
	// two slots of the whole context: 100000 / 2 on the 8192 grid
	if r.MaxContext != 49152 || r.RecommendedContext != 40960 || r.CtxTrain != 131072 || r.Cap != 131072 || r.Spec != "0" || r.Slots != 0 {
		t.Fatalf("%+v", r)
	}
	if r.Probes[1].OK || r.Probes[1].ShortMiB == nil || *r.Probes[1].ShortMiB != (2*131072)/100-1000 {
		t.Fatalf("probe %+v", r.Probes[1])
	}
	if r.DecodeTokS == nil || *r.DecodeTokS != 340.3 || r.FreeAfterStartMiB == nil || *r.FreeAfterStartMiB != 15000 {
		t.Fatalf("decode %v free %v", r.DecodeTokS, r.FreeAfterStartMiB)
	}
	for _, l := range e.raw(t) {
		if !strings.Contains(l.Ini, `"kv-pool": "full"`) || !strings.Contains(l.Ini, `"spec": 0`) || !strings.Contains(l.Ini, `"max-running": 2`) {
			t.Fatalf("launch %s", l.Ini)
		}
	}
	np := ProfileFromResult(p, r, "t", "T")
	if o := np.Options; o["max-context"] != 40960 || o["spec"] != 0 || o["max-running"] != 2 || o["kv"] != "int8" || o["kv-pool"] != nil {
		t.Fatalf("saved %v", o)
	}
	e.noProbeFolders(t)
}

func TestBasaltDoesNotFitAndCancel(t *testing.T) {
	e, p := basaltSetup(t, "FAKE_FIT_CONTEXT=1000")
	_, err := Run(context.Background(), e.cfg, p, Options{})
	if kindOf(err) != KindDoesNotFit || !strings.Contains(err.Error(), "MiB short") || !strings.Contains(err.Error(), "spec 0") {
		t.Fatalf("err %v", err)
	}
	e.noProbeFolders(t)

	e, p = basaltSetup(t, "FAKE_MODE=hang")
	ctx, cancel := context.WithTimeout(context.Background(), 700*time.Millisecond)
	defer cancel()
	if _, err := Run(ctx, e.cfg, p, Options{}); kindOf(err) != KindCancelled {
		t.Fatalf("err %v", err)
	}
	e.noProbeFolders(t)
}

// Basalt's Python is made once, before the first probe, and every probe uses it.
func TestPrepareOnce(t *testing.T) {
	e, p := basaltSetup(t, "FAKE_FIT_CONTEXT=20000")
	n := 0
	e.cfg.Prepare = func(context.Context, func(string)) (string, error) { n++; return `C:\made\python.exe`, nil }
	if _, err := Run(context.Background(), e.cfg, p, Options{Bench: noBench(), MaxContext: 32768}); err != nil {
		t.Fatal(err)
	}
	ls := e.raw(t)
	if n != 1 || len(ls) < 2 {
		t.Fatalf("prepared %d times, %d launches", n, len(ls))
	}
	for _, l := range ls {
		if !strings.Contains(strings.Join(l.Argv, " "), `--python C:\made\python.exe`) {
			t.Fatalf("argv %v", l.Argv)
		}
	}
}

func TestLlamaRun(t *testing.T) {
	e, p := llamaSetup(t, "FAKE_FIT_CONTEXT=100000")
	r, err := Run(context.Background(), e.cfg, p, Options{MaxConcurrency: 2, Bench: &Bench{Enabled: true, Requests: 2}})
	if err != nil {
		t.Fatal(err)
	}
	// the context is split among the slots: the bound is 65536 x 2
	if r.CtxTrain != 65536 || r.Cap != 131072 || r.Slots != 2 || r.MaxContext != 98304 || r.RecommendedContext != 90112 || r.Spec != "none" {
		t.Fatalf("%+v", r)
	}
	if r.DecodeTokS == nil || *r.DecodeTokS != 52.5 && *r.DecodeTokS != 52.4 {
		t.Fatalf("decode %v (%+v)", r.DecodeTokS, r.Bench)
	}
	for _, l := range e.raw(t) {
		a := strings.Join(l.Argv, " ")
		if !strings.Contains(a, "--fit off") || !strings.Contains(a, "--n-gpu-layers all") || !strings.Contains(a, "--parallel 2") {
			t.Fatalf("argv %s", a)
		}
	}
	np := ProfileFromResult(p, r, "t", "T")
	if o := np.Options; o["ctx-size"] != 90112 || o["fit"] != "off" || o["n-gpu-layers"] != "all" || o["parallel"] != 2 || o["max-context"] != nil {
		t.Fatalf("saved %v", o)
	}
	e.noProbeFolders(t)
}

// A llama-server that starts but dies at the first prompt does not fit (41.1).
func TestLlamaFirstPromptOOM(t *testing.T) {
	e, p := llamaSetup(t, "FAKE_FIT_CONTEXT=60000", "FAKE_PROMPT_FIT_CONTEXT=40000")
	r, err := Run(context.Background(), e.cfg, p, Options{Bench: noBench()})
	if err != nil {
		t.Fatal(err)
	}
	if r.MaxContext != 32768 {
		t.Fatalf("%+v", r)
	}
	at := 0
	for _, p := range r.Probes {
		if p.AtRequest {
			at++
			if p.OK || p.Context <= 40000 || p.Context > 60000 {
				t.Fatalf("%+v", p)
			}
		}
	}
	if at == 0 {
		t.Fatalf("no probe failed at the prompt: %+v", r.Probes)
	}
}

// Stage 41.7: with many parallel requests the smallest try still holds the test prompt per request,
// and the server's api-key is sent.
func TestLlamaManySlotsAndKey(t *testing.T) {
	e, p := llamaSetup(t, "FAKE_FIT_CONTEXT=200000", "FAKE_SLOT_MIN=4096")
	p.Options["api-key"] = "secret"
	r, err := Run(context.Background(), e.cfg, p, Options{MaxConcurrency: 16, Bench: &Bench{Enabled: true, Requests: 1}})
	if err != nil {
		t.Fatal(err)
	}
	if r.MinContext != 65536 || r.Probes[0].Context != 65536 || r.MaxContext != 196608 || r.DecodeTokS == nil {
		t.Fatalf("%+v", r)
	}
	if _, err := Run(context.Background(), e.cfg, p, Options{MaxConcurrency: 16, MaxContext: 32768}); kindOf(err) != KindInvalid || !strings.Contains(err.Error(), "65536") {
		t.Fatalf("err %v", err)
	}
}

func TestLlamaOtherFailure(t *testing.T) {
	e, p := llamaSetup(t, "FAKE_MODE=arg-error")
	if _, err := Run(context.Background(), e.cfg, p, Options{}); kindOf(err) != KindProbeFailed || !strings.Contains(err.Error(), "--bogus-opt") {
		t.Fatalf("err %v", err)
	}
}
