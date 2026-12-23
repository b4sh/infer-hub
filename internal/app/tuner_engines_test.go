package app

import (
	"context"
	"path/filepath"
	"strings"
	"testing"

	"infer-hub/internal/basalt"
	"infer-hub/internal/llamacpp"
	"infer-hub/internal/supervisor"
	"infer-hub/internal/tuner"
)

// Stage 41.4: the API runs the assistant for dense Basalt and llama.cpp models with the engine's
// own exe, and refuses MoE and unknown ones with the reason.
func TestTunerBasaltAPI(t *testing.T) {
	e := basaltEnv(t, "FAKE_FIT_CONTEXT=30000", "FAKE_DELAY_MS=10")
	fakeGPUs(e)
	refused := func(want string) {
		t.Helper()
		_, err := e.app.StartTuner(TunerRequest{ProfileID: "b-default"})
		kindOf(t, err, 400, KindInvalid)
		pv, _ := e.app.Profile("b-default")
		if !strings.Contains(err.Message, want) || pv.Tune == nil || !strings.Contains(err.Message, pv.Tune.Why) || pv.Tune.Why == "" {
			t.Fatalf("%v, view %+v", err, pv.Tune)
		}
	}
	write := func(kv map[string]any) {
		t.Helper()
		kv["general.architecture"], kv["museglimmer.context_length"] = "museglimmer", 65536
		if err := basalt.WriteTestPackKV(filepath.Join(e.models, "b.basalt"), "B", kv); err != nil {
			t.Fatal(err)
		}
	}
	refused("does not tell") // junk file
	write(map[string]any{"museglimmer.expert_count": 8})
	refused("experts take")
	write(map[string]any{})
	if _, err := e.app.StartTuner(TunerRequest{ProfileID: "b-default", Options: tuner.Options{Target: tuner.TargetMaxContext, Bench: &tuner.Bench{Enabled: true, Requests: 1}}}); err != nil {
		t.Fatal(err)
	}
	s := e.waitTuner(t)
	if s.Error != nil || s.Result == nil || s.Result.MaxContext != 24576 || s.Result.Cap != 65536 || len(s.Bench) != 1 {
		t.Fatalf("%+v %+v", s, s.Error)
	}
	pv, err := e.app.SaveTunerProfile("b-tuned", "B tuned")
	if err != nil {
		t.Fatal(err)
	}
	if pv.Options["kv-pool"] != nil || pv.Measured == nil || pv.Measured.MaxContext != 24576 {
		t.Fatalf("%+v", pv.Options)
	}
	if err := e.app.StartServer("b-tuned"); err != nil {
		t.Fatal(err)
	}
	e.waitState(t, supervisor.Ready)
}

func TestTunerLlamaAPI(t *testing.T) {
	e := llamaEnv(t, "llama", nil, "FAKE_FIT_CONTEXT=30000", "FAKE_DELAY_MS=10")
	fakeGPUs(e)
	if _, err := e.app.StartTuner(TunerRequest{ProfileID: "l-default", Options: tuner.Options{MaxContext: 65536, Bench: &tuner.Bench{}}}); err != nil {
		t.Fatal(err)
	}
	s := e.waitTuner(t)
	if s.Error != nil || s.Result == nil || s.Result.MaxContext != 24576 {
		t.Fatalf("%+v %+v", s, s.Error)
	}
	pv, err := e.app.SaveTunerProfile("l-tuned", "L tuned")
	if err != nil || pv.Options["fit"] != "off" || pv.Options["n-gpu-layers"] != "all" {
		t.Fatalf("%+v %v", pv, err)
	}
	_, err = e.app.StartTuner(TunerRequest{ProfileID: "l-default", Options: tuner.Options{Target: tuner.TargetFast}})
	kindOf(t, err, 400, KindInvalid) // no drafter
	// a cap too low for the parallel requests is refused at once, not by a run without events (41.7)
	_, low := e.app.StartTuner(TunerRequest{ProfileID: "l-default", Options: tuner.Options{MaxConcurrency: 16, MaxContext: 32768}})
	kindOf(t, low, 400, KindInvalid)
	if !strings.Contains(low.Message, "65536") || e.app.TunerStatus().Running {
		t.Fatal(low.Message)
	}
	if !strings.Contains(err.Message, "no drafter") {
		t.Fatal(err.Message)
	}
	llamacpp.NewGGUF().Str("general.architecture", "llama").U32("llama.expert_count", 8).Write(filepath.Join(e.models, `M\m.gguf`))
	_, err = e.app.StartTuner(TunerRequest{ProfileID: "l-default"})
	kindOf(t, err, 400, KindInvalid)
}

// Stage 41.2: a context that does not fit on Basalt is an OOM with the numbers and no step-down,
// even when the profile has it on.
func TestBasaltOOMNoStepDown(t *testing.T) {
	e := basaltEnv(t, "FAKE_FIT_CONTEXT=10000")
	pv, _ := e.app.Profile("b-default")
	p := pv.Profile
	p.ContextStepDown.Enabled, p.ContextStepDown.Step, p.ContextStepDown.Min = true, 8192, 8192
	if _, err := e.app.PutProfile("b-default", p); err != nil {
		t.Fatal(err)
	}
	if err := e.app.StartServer("b-default"); err != nil {
		t.Fatal(err)
	}
	if st := waitStart(t, e); st != supervisor.Failed {
		t.Fatal(st)
	}
	le := lastError(e)
	if le.Kind != supervisor.KindOOM || le.OOM == nil || le.OOM.ShortMiB == nil || !strings.Contains(le.Message, "MiB available") {
		t.Fatalf("%+v", le)
	}
	if n := len(e.app.Status(context.Background(), false).Server.Run.StepDowns); n != 0 {
		t.Fatalf("%d step-downs", n)
	}
}
