package supervisor

import (
	"encoding/json"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"infer-hub/internal/config"
	"infer-hub/internal/logparse"
	"infer-hub/internal/testsrv"
)

// setupBasalt is setup with a .basalt profile (unreadable pack: family unknown) started through
// the fake's Basalt mode (`serve --config <json>`).
func setupBasalt(t *testing.T, ctx int, fake ...string) *env {
	t.Helper()
	e := setup(t, ctx, fake...)
	os.WriteFile(filepath.Join(e.req.ModelsDir, "m.basalt"), []byte("junk"), 0o644)
	p := config.DefaultProfile("b1", "m.basalt")
	p.Options = map[string]any{"max-context": json.Number("16384"), "kv": "int8"}
	p.ContextStepDown.Enabled = true // must not matter: Basalt has no OOM step-down (§3.4)
	e.req.Profile = p
	e.req.IniPath = filepath.Join(filepath.Dir(e.req.IniPath), "b1.json")
	e.req.Exe = testsrv.Exe()
	return e
}

func (r *rec) server(kind logparse.Kind) []*logparse.Event {
	r.mu.Lock()
	defer r.mu.Unlock()
	var out []*logparse.Event
	for _, e := range r.ev {
		if e.Type == EvServer && e.Server.Kind == kind {
			out = append(out, e.Server)
		}
	}
	return out
}

// Ready from the weights line or from /health 200 with loaded true, never from `[server] ready`
// or /health 200 with loaded false (the real one, 21.10); the URL is the
// server port; the launch is the JSON with argv `serve --config`.
func TestBasaltReady(t *testing.T) {
	for _, mode := range []string{"both", "health", "line"} {
		t.Run(mode, func(t *testing.T) {
			e := setupBasalt(t, 16384, "FAKE_READY="+mode, "FAKE_DELAY_MS=600")
			t0 := time.Now()
			res, err := e.sup.Start(e.req)
			if err != nil {
				t.Fatal(err)
			}
			if d := time.Since(t0); d < 500*time.Millisecond {
				t.Fatalf("ready after %s: before the load (the [server] ready line or /health loaded false)", d)
			}
			if want := "http://127.0.0.1:" + itoa(e.port); res.URL != want {
				t.Fatalf("url %q, want %q", res.URL, want)
			}
			l := e.launches(t)
			if len(l) != 1 || strings.Join(l[0].Argv[:2], " ") != "serve --config" || !strings.Contains(l[0].Ini, `"port": `+itoa(e.port)) {
				t.Fatalf("%+v", l)
			}
			if e.sup.State() != Ready {
				t.Fatal(e.sup.State())
			}
		})
	}
}

func itoa(n int) string { b, _ := json.Marshal(n); return string(b) }

// Start errors: the engine's text, no step-down, no retry.
func TestBasaltStartErrors(t *testing.T) {
	for _, c := range []struct{ mode, kind, want string }{
		{"bad-option", KindFatal, "--bogus is not an engine flag"},
		{"bad-python", KindFatal, `cannot run C:\nope\python.exe`},
		{"vram", KindFatal, "no VRAM is left for the expert cache"},
		{"ram-retry", KindFatal, "--resident-budget-gib 40 too high"},
	} {
		t.Run(c.mode, func(t *testing.T) {
			e := setupBasalt(t, 16384, "FAKE_MODE="+c.mode)
			_, err := e.sup.Start(e.req)
			if kind(t, err) != c.kind || !strings.Contains(err.Error(), c.want) {
				t.Fatalf("%s: %v", kind(t, err), err)
			}
			if n := len(e.launches(t)); n != 1 {
				t.Fatalf("%d launches (step-down?)", n)
			}
			if e.ev.count(EvStepDown) != 0 || len(e.sup.Status().Run.StepDowns) != 0 {
				t.Fatal("step-down for Basalt")
			}
			if c.mode == "ram-retry" && len(e.ev.server(logparse.KindMonitorWarn)) != 2 {
				t.Fatal("start retries are not Monitor warnings")
			}
			if c.mode == "bad-option" && !strings.HasPrefix(err.Error(), "model 'm.basalt'") {
				t.Fatalf("first error line is not first: %q", err)
			}
		})
	}
}

// Done lines → request stats; the RAM guard line → a Monitor warning, not a failure.
func TestBasaltStatsAndWarnings(t *testing.T) {
	e := setupBasalt(t, 16384, "FAKE_REQUESTS=2")
	if _, err := e.sup.Start(e.req); err != nil {
		t.Fatal(err)
	}
	waitFor(t, "warning", func() bool { return e.sup.Status().Run.Warnings == 1 })
	r := e.sup.Status().Run
	if r.Requests != 2 || r.LastDecodeTokS != 342.3 || *r.LastAcceptPct != 100 || *r.LastExpertHitPct != 98.3 ||
		!strings.Contains(r.LastWarning, "RAM low: 3061 MiB free < 3072 MiB guard") {
		t.Fatalf("%+v", r)
	}
	done := e.ev.server(logparse.KindRequestDone)
	if q := done[0].Request; q.PromptTokens != 2036 || q.CachedTokens != 2032 || q.OutputTokens != 64 {
		t.Fatalf("%+v", q)
	}
	if e.sup.State() != Ready {
		t.Fatal("RAM warning stopped the server")
	}
	// a chat request through the server: one more done line
	resp, err := http.Post("http://127.0.0.1:"+itoa(e.port)+"/v1/chat/completions", "application/json", strings.NewReader(`{}`))
	if err != nil {
		t.Fatal(err)
	}
	io.Copy(io.Discard, resp.Body)
	resp.Body.Close()
	waitFor(t, "third request", func() bool { return e.sup.Status().Run.Requests == 3 })
}

func TestBasaltCrashAndStop(t *testing.T) {
	e := setupBasalt(t, 16384, "FAKE_MODE=crash-after-ready")
	if _, err := e.sup.Start(e.req); err != nil {
		t.Fatal(err)
	}
	waitFor(t, "failed", func() bool { return e.sup.State() == Failed })
	if m := e.sup.Status().LastError.Message; m != "basalt exited unexpectedly with code 3" {
		t.Fatal(m)
	}
	e = setupBasalt(t, 16384, "FAKE_MODE=hang")
	go func() { time.Sleep(300 * time.Millisecond); e.sup.Stop() }()
	if _, err := e.sup.Start(e.req); kind(t, err) != KindStopped {
		t.Fatal(err)
	}
}
