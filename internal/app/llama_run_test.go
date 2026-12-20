package app

import (
	"context"
	"encoding/json"
	"fmt"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"infer-hub/internal/config"
	"infer-hub/internal/failures"
	"infer-hub/internal/llamacpp"
	"infer-hub/internal/supervisor"
)

// llamaEnv is newEnv with llamaServerExe = the test binary copied to llama-server.exe and an
// "l-default" profile for M\m.gguf (family arch); opts replace options of the default profile.
func llamaEnv(t *testing.T, arch string, opts map[string]any, fake ...string) *env {
	e := newEnv(t, true, fake...)
	exe := copyAs(t, "llama-server.exe")
	patch, _ := json.Marshal(map[string]any{"llamaServerExe": exe})
	if _, err := e.app.UpdateSettings(context.Background(), patch); err != nil {
		t.Fatal(err)
	}
	if err := llamacpp.WriteTestGGUF(filepath.Join(e.models, `M\m.gguf`), arch, "M"); err != nil {
		t.Fatal(err)
	}
	p := config.DefaultProfile("l-default", `M\m.gguf`)
	llamacpp.Models{}.ApplyDefaults(&p, e.models, nil)
	for k, v := range opts {
		if v == nil {
			delete(p.Options, k)
		} else {
			p.Options[k] = v
		}
	}
	if _, err := e.app.CreateProfile(p); err != nil {
		t.Fatal(err)
	}
	return e
}

// waitStart waits until the server is Ready or Failed and returns the state.
func waitStart(t *testing.T, e *env) supervisor.State {
	t.Helper()
	var st supervisor.State
	waitFor(t, "ready or failed", func() bool {
		st = e.app.Status(context.Background(), false).Server.State
		return st == supervisor.Ready || st == supervisor.Failed
	})
	return st
}

func lastError(e *env) *supervisor.Error {
	return e.app.Status(context.Background(), false).Server.LastError
}

// Stage 36.6: ready by /health and by the log; the run is llamacpp's.
func TestLlamaReady(t *testing.T) {
	for _, ready := range []string{"both", "health", "line"} {
		e := llamaEnv(t, "llama", nil, "FAKE_READY="+ready)
		if err := e.app.StartServer("l-default"); err != nil {
			t.Fatal(err)
		}
		if st := waitStart(t, e); st != supervisor.Ready {
			t.Fatalf("%s: %s %+v", ready, st, lastError(e))
		}
		r := e.app.Status(context.Background(), false).Server.Run
		if r.Engine != "llamacpp" || r.KVTokens != 32768 || r.FreeMiB != nil {
			t.Fatalf("%s: run %+v", ready, r)
		}
		e.app.StopServer()
	}
	// not a start without the exe
	e := newEnv(t, true)
	if err := llamacpp.WriteTestGGUF(filepath.Join(e.models, "x.gguf"), "llama", "x"); err != nil {
		t.Fatal(err)
	}
	e.app.Rescan()
	err := e.app.StartServer("x-default")
	kindOf(t, err, 409, KindSetup)
	if !strings.Contains(err.Message, "set llama-server.exe in Settings") {
		t.Fatal(err.Message)
	}
}

// Stage 36.6: start errors give the engine's lines; the fitting E line is not one.
func TestLlamaStartErrors(t *testing.T) {
	for _, c := range []struct {
		mode, kind, want string
	}{
		{"arg-error", supervisor.KindFatal, "error: invalid argument: --bogus-opt"},
		{"missing-model", supervisor.KindFatal, "failed to open GGUF file"},
		{"assert", supervisor.KindOOM, "cudaMalloc failed: out of memory"},
	} {
		e := llamaEnv(t, "llama", nil, "FAKE_MODE="+c.mode)
		if err := e.app.StartServer("l-default"); err != nil {
			t.Fatal(err)
		}
		if st := waitStart(t, e); st != supervisor.Failed {
			t.Fatalf("%s: %s", c.mode, st)
		}
		se := lastError(e)
		if se == nil || se.Kind != c.kind || !strings.Contains(se.Message, c.want) {
			t.Fatalf("%s: %+v", c.mode, se)
		}
		if c.mode == "missing-model" && strings.Contains(se.Message, "encountered an error while trying to fit") {
			t.Errorf("fit warning in the failure: %s", se.Message)
		}
	}
	e := llamaEnv(t, "llama", nil, "FAKE_MODE=fit-warn")
	if err := e.app.StartServer("l-default"); err != nil {
		t.Fatal(err)
	}
	if st := waitStart(t, e); st != supervisor.Ready {
		t.Fatalf("fit-warn: %s %+v", st, lastError(e))
	}
	time.Sleep(500 * time.Millisecond) // past KillGrace: still running
	if st := e.app.Status(context.Background(), false).Server.State; st != supervisor.Ready {
		t.Fatalf("fit-warn after grace: %s", st)
	}
	e.app.StopServer()
}

// Stage 36.6: with fit off an OOM steps the ctx-size down; with fit on it does not.
func TestLlamaStepDown(t *testing.T) {
	stepOn := func(e *env) {
		pv, _ := e.app.Profile("l-default")
		p := pv.Profile
		p.ContextStepDown = config.StepDown{Enabled: true, Step: 8192, Min: 8192}
		if _, err := e.app.PutProfile(p.ID, p); err != nil {
			t.Fatal(err)
		}
	}
	e := llamaEnv(t, "llama", map[string]any{"fit": "off", "n-gpu-layers": "all"}, "FAKE_FIT_CONTEXT=20000")
	stepOn(e)
	if err := e.app.StartServer("l-default"); err != nil {
		t.Fatal(err)
	}
	if st := waitStart(t, e); st != supervisor.Ready {
		t.Fatalf("%s %+v", st, lastError(e))
	}
	r := e.app.Status(context.Background(), false).Server.Run
	if r.Context != 16384 || r.InitialContext != 32768 || len(r.StepDowns) != 2 || r.KVTokens != 16384 ||
		!strings.Contains(strings.Join(r.Argv, " "), "--ctx-size 16384") {
		t.Fatalf("run %+v", r)
	}
	e.app.StopServer()

	e = llamaEnv(t, "llama", nil, "FAKE_MODE=assert") // fit on (default), an OOM at start
	stepOn(e)
	if err := e.app.StartServer("l-default"); err != nil {
		t.Fatal(err)
	}
	if st := waitStart(t, e); st != supervisor.Failed {
		t.Fatal(st)
	}
	if se := lastError(e); se == nil || se.Kind != supervisor.KindOOM || len(e.app.Status(context.Background(), false).Server.Run.StepDowns) != 0 {
		t.Fatalf("%+v", se)
	}
}

// Review of Stage 36: without ctx-size the context comes from the server (fit on: its
// n_ctx_slot line), and with fit off it is the model's trained context with no step-down.
func TestLlamaUnsetContext(t *testing.T) {
	e := llamaEnv(t, "llama", map[string]any{"ctx-size": nil}, "FAKE_UNSET_CTX=232960")
	if err := e.app.StartServer("l-default"); err != nil {
		t.Fatal(err)
	}
	if st := waitStart(t, e); st != supervisor.Ready {
		t.Fatalf("%s %+v", st, lastError(e))
	}
	r := e.app.Status(context.Background(), false).Server.Run
	if r.Context != 232960 || r.InitialContext != 232960 || r.KVTokens != 232960 || strings.Contains(strings.Join(r.Argv, " "), "--ctx-size") {
		t.Fatalf("run %+v", r)
	}
	e.app.StopServer()

	// fit off, no ctx-size: the GGUF's context_length, an OOM, no step-down
	e = llamaEnv(t, "llama", map[string]any{"ctx-size": nil, "fit": "off"}, "FAKE_UNSET_CTX=1048576", "FAKE_FIT_CONTEXT=20000")
	if err := llamacpp.NewGGUF().Str("general.architecture", "llama").U32("llama.context_length", 1048576).Write(filepath.Join(e.models, `M\m.gguf`)); err != nil {
		t.Fatal(err)
	}
	pv, _ := e.app.Profile("l-default")
	p := pv.Profile
	p.ContextStepDown = config.StepDown{Enabled: true, Step: 8192, Min: 8192}
	if _, err := e.app.PutProfile(p.ID, p); err != nil {
		t.Fatal(err)
	}
	if err := e.app.StartServer("l-default"); err != nil {
		t.Fatal(err)
	}
	if st := waitStart(t, e); st != supervisor.Failed {
		t.Fatal(st)
	}
	se := lastError(e)
	r = e.app.Status(context.Background(), false).Server.Run
	if se == nil || se.Kind != supervisor.KindOOM || !strings.Contains(se.Message, "(1048576 tokens); set ctx-size in the profile") ||
		len(r.StepDowns) != 0 || r.Context != 1048576 {
		t.Fatalf("%+v run %+v", se, r)
	}
}

// Review of Stage 36: the ready event carries the server's context even when the context line is
// read after /health said ready.
func TestLlamaUnsetContextLateLine(t *testing.T) {
	e := llamaEnv(t, "llama", map[string]any{"ctx-size": nil}, "FAKE_UNSET_CTX=232960", "FAKE_READY=health", "FAKE_CTX_LINE_AFTER_MS=400")
	evs, stop := e.app.Subscribe()
	defer stop()
	if err := e.app.StartServer("l-default"); err != nil {
		t.Fatal(err)
	}
	deadline := time.After(20 * time.Second)
	for {
		select {
		case ev := <-evs:
			se, ok := ev.Data.(supervisor.Event)
			if !ok || se.Type != supervisor.EvReady {
				continue
			}
			if se.Context != 232960 {
				t.Fatalf("ready with context %d", se.Context)
			}
			return
		case <-deadline:
			t.Fatalf("no ready event: %+v", lastError(e))
		}
	}
}

// Review of Stage 36: option names are stored normalized, so the context, step-down and the UI
// read `ctx-size` and `mmproj` however they were typed.
func TestLlamaOptionNamesNormalized(t *testing.T) {
	e := llamaEnv(t, "llama", map[string]any{"ctx-size": nil, "--ctx-size": 16384, "MMPROJ": `M\mm.gguf`, "Flash_Attn": "on", "flash-attn": nil})
	pv, err := e.app.Profile("l-default")
	if err != nil {
		t.Fatal(err)
	}
	o := pv.Profile.Options
	if o["ctx-size"] == nil || o["mmproj"] != `M\mm.gguf` || o["flash-attn"] != "on" || o["--ctx-size"] != nil || o["MMPROJ"] != nil {
		t.Fatalf("%v", o)
	}
	// two spellings of one option stay as typed: the save is refused with the launch's message
	p := pv.Profile
	p.Options["CTX_SIZE"] = 8192
	if _, e2 := e.app.PutProfile(p.ID, p); e2 == nil || !strings.Contains(fmt.Sprint(e2.Problems), "same option") {
		t.Fatalf("%+v", e2)
	}
}

// Stage 36.6: request lines → usage (§3.2), metrics with draft acceptance.
func TestLlamaUsageAndMetrics(t *testing.T) {
	e := llamaEnv(t, "llama", map[string]any{"model-draft": `M\dflash.gguf`, "spec-type": "draft-dflash"}, "FAKE_REQUESTS=2")
	if err := e.app.StartServer("l-default"); err != nil {
		t.Fatal(err)
	}
	if st := waitStart(t, e); st != supervisor.Ready {
		t.Fatalf("%s %+v", st, lastError(e))
	}
	waitFor(t, "2 counted requests", func() bool { return e.app.Usage().Profiles["l-default"].Requests == 2 })
	if pu := e.app.Usage().Profiles["l-default"]; pu.PromptTokens != 6336 || pu.CachedTokens != 6334 || pu.OutputTokens != 512 {
		t.Fatalf("%+v", pu)
	}
	m := e.app.Metrics().Requests
	if len(m) != 2 || m[1].DecodeTokS != 51 || m[1].AcceptPct == nil || *m[1].AcceptPct < 71 || m[1].PromptTokens != 3168 {
		t.Fatalf("%+v", m)
	}
	r := e.app.Status(context.Background(), false).Server.Run
	if r.Requests != 2 || r.SpecAccepted != 436 || r.SpecDrafted != 612 || r.LastAcceptPct == nil {
		t.Fatalf("run %+v", r)
	}
	e.app.StopServer()
}

// Stage 36.6: Muse Glimmer's unparsed markup through the proxy is a tool failure (JSON and SSE)
// with the tool's name; the record holds the .args text and engine llamacpp.
func TestLlamaToolMarkup(t *testing.T) {
	e := llamaEnv(t, "muse-glimmer", nil, "FAKE_CHAT=markup")
	if err := e.app.StartServer("l-default"); err != nil {
		t.Fatal(err)
	}
	if st := waitStart(t, e); st != supervisor.Ready {
		t.Fatalf("%s %+v", st, lastError(e))
	}
	url := e.app.Status(context.Background(), false).Proxy.URL
	chat(t, url, false)
	chat(t, url, true)
	e.app.FlushFailures()
	l, ae := e.app.Failures()
	if ae != nil || len(l) != 2 || l[0].ToolName == nil || *l[0].ToolName != "shell" {
		t.Fatalf("%+v %v", l, ae)
	}
	raw, _ := e.app.FailureRaw(l[0].ID)
	var r failures.Record
	if err := json.Unmarshal(raw, &r); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(r.Ini, "--ctx-size\n32768\n") || r.Versions.Engine != "llamacpp" || r.Analysis == nil ||
		!strings.HasPrefix(r.Analysis.Markup, "<|message|>") {
		t.Fatalf("%+v", r)
	}
	e.app.StopServer()
}

// Stage 36.6: the log has no tool-call count, so the proxy's parsed tool calls are counted.
func TestLlamaToolCallsCounted(t *testing.T) {
	e := llamaEnv(t, "llama", nil, "FAKE_CHAT=tools")
	if err := e.app.StartServer("l-default"); err != nil {
		t.Fatal(err)
	}
	if st := waitStart(t, e); st != supervisor.Ready {
		t.Fatalf("%s %+v", st, lastError(e))
	}
	st := e.app.Status(context.Background(), false)
	chat(t, st.Proxy.URL, false)
	chat(t, st.Proxy.URL, true)
	waitFor(t, "2 requests", func() bool { return e.app.Status(context.Background(), false).Server.Run.Requests == 2 })
	st = e.app.Status(context.Background(), false)
	if st.Server.Run.ToolCalls != 4 || st.Proxy.Stats.ToolCalls != 4 || st.Proxy.Stats.ToolFailures != 0 {
		t.Fatalf("run %d, proxy %+v", st.Server.Run.ToolCalls, st.Proxy.Stats)
	}
	e.app.StopServer()
}
