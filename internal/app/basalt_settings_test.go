package app

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"infer-hub/internal/basalt"
	"infer-hub/internal/config"
	"infer-hub/internal/failures"
	"infer-hub/internal/proxy"
	"infer-hub/internal/supervisor"
	"infer-hub/internal/testsrv"
)

// fakeBasalt makes <top>\bin\basalt.exe (and the .venv python when withPython).
func fakeBasalt(t *testing.T, withPython bool) (exe, python string) {
	top := t.TempDir()
	exe = filepath.Join(top, "bin", "basalt.exe")
	os.MkdirAll(filepath.Dir(exe), 0o755)
	os.WriteFile(exe, []byte("x"), 0o644)
	python = filepath.Join(top, ".venv", "Scripts", "python.exe")
	if withPython {
		os.MkdirAll(filepath.Dir(python), 0o755)
		os.WriteFile(python, []byte("x"), 0o644)
	}
	return exe, python
}

// Stage 21.3: basaltExe / basaltPython in UpdateSettings and Setup.
func TestBasaltSettings(t *testing.T) {
	e := newEnv(t, true)
	ctx := context.Background()
	put := func(v any) (*SettingsResult, *Error) {
		b, _ := json.Marshal(v)
		return e.app.UpdateSettings(ctx, b)
	}
	// unset: optional, not counted for Ready
	st := e.app.Status(ctx, false)
	if !st.Setup.Ready || st.Setup.Basalt.OK || st.Setup.Basalt.Error != "not set" {
		t.Fatalf("%+v", st.Setup)
	}

	exe, py := fakeBasalt(t, false)
	for _, c := range []struct {
		patch map[string]any
		msg   string
	}{
		{map[string]any{"basaltExe": `relative\basalt.exe`}, "absolute"},
		{map[string]any{"basaltExe": filepath.Join(filepath.Dir(exe), "strata.exe")}, "must name basalt.exe"},
		{map[string]any{"basaltExe": filepath.Join(t.TempDir(), "basalt.exe")}, "not found"},
		{map[string]any{"basaltExe": exe, "basaltPython": filepath.Join(t.TempDir(), "python.exe")}, "basaltPython not found"},
		{map[string]any{"basaltExe": exe, "basaltPython": "python.exe"}, "basaltPython must be an absolute path"},
	} {
		_, err := put(c.patch)
		kindOf(t, err, 400, KindInvalid)
		if !strings.Contains(err.Message, c.msg) {
			t.Errorf("%v: %q, want %q", c.patch, err.Message, c.msg)
		}
	}

	// valid exe, no python: no --python; a directory is completed with basalt.exe
	res, err := put(map[string]any{"basaltExe": `"` + filepath.Dir(exe) + `"`})
	if err != nil {
		t.Fatal(err)
	}
	if res.Settings.BasaltExe != exe || !res.Setup.Basalt.OK || res.Setup.Basalt.Python != "" || !res.Setup.Ready {
		t.Fatalf("%+v", res)
	}
	// the install's python appears: used as the default
	os.MkdirAll(filepath.Dir(py), 0o755)
	os.WriteFile(py, []byte("x"), 0o644)
	res, err = put(map[string]any{"basaltPython": py})
	if err != nil || res.Setup.Basalt.Python != py {
		t.Fatalf("%+v %v", res, err)
	}
	saved, _ := e.store.Settings()
	if saved.BasaltExe != exe || saved.BasaltPython != py || saved.NinferServe != testsrv.Exe() || saved.ModelsDir != e.models {
		t.Fatalf("saved %+v", saved)
	}
	// clearing works
	if res, err = put(map[string]any{"basaltExe": "", "basaltPython": ""}); err != nil || res.Setup.Basalt.OK {
		t.Fatalf("%+v %v", res, err)
	}
}

func TestBasaltSettingsBusy(t *testing.T) {
	e := newEnv(t, true)
	exe, _ := fakeBasalt(t, true)
	if err := e.app.StartServer("m-default"); err != nil {
		t.Fatal(err)
	}
	e.waitState(t, supervisor.Ready)
	b, _ := json.Marshal(map[string]any{"basaltExe": exe})
	_, err := e.app.UpdateSettings(context.Background(), b)
	kindOf(t, err, 409, KindConflict)
	e.app.StopServer()
}

// Stage 21.5: a Basalt profile previews as launch JSON + `basalt.exe serve`; it cannot start
// without basaltExe.
func TestBasaltPreviewAndStart(t *testing.T) {
	e := newEnv(t, true)
	os.WriteFile(filepath.Join(e.models, "b.basalt"), []byte("junk"), 0o644)
	p := config.DefaultProfile("b-default", "b.basalt")
	basalt.Models{}.ApplyDefaults(&p, e.models, nil)
	if _, err := e.app.CreateProfile(p); err != nil {
		t.Fatal(err)
	}
	st := e.app.Settings()
	pv := e.app.Preview(p)
	if !pv.OK || !strings.HasSuffix(pv.IniPath, `launch\b-default.json`) ||
		!strings.Contains(pv.Ini, fmt.Sprintf(`"port": %d`, st.ServerPort)) || !strings.Contains(pv.Ini, `"max-context": 32768`) {
		t.Fatalf("%+v", pv)
	}
	if strings.Join(pv.Argv, " ") != "basalt.exe serve --config "+pv.IniPath {
		t.Fatalf("argv %v", pv.Argv)
	}
	err := e.app.StartServer("b-default")
	kindOf(t, err, 409, KindSetup)
	if !strings.Contains(err.Message, "set basalt.exe in Settings") {
		t.Fatal(err.Message)
	}

	exe, py := fakeBasalt(t, true)
	b, _ := json.Marshal(map[string]any{"basaltExe": exe})
	if _, err := e.app.UpdateSettings(context.Background(), b); err != nil {
		t.Fatal(err)
	}
	pv = e.app.Preview(p)
	if want := []string{exe, "serve", "--config", pv.IniPath, "--python", py}; strings.Join(pv.Argv, "|") != strings.Join(want, "|") {
		t.Fatalf("argv %v", pv.Argv)
	}
	bad := p
	bad.Options = map[string]any{"port": 1, "route-prior": 1}
	if pv := e.app.Preview(bad); pv.OK || len(pv.Errors) != 1 || len(pv.Warnings) != 1 {
		t.Fatalf("%+v", pv)
	}
}

// Stage 21.7: a Basalt profile runs on the fake (the test binary copied to bin\basalt.exe):
// usage counts prompt / cached / output from the done lines, metrics carry acceptance and
// expert hit, the RAM guard line reaches subscribers as a monitor-warn server event.
func TestBasaltRunUsageAndWarnings(t *testing.T) {
	e := basaltEnv(t, "FAKE_REQUESTS=2")
	if err := e.app.StartServer("b-default"); err != nil {
		t.Fatal(err)
	}
	e.waitState(t, supervisor.Ready)
	if r := e.app.Status(context.Background(), false).Server.Run; r == nil || r.Engine != "basalt" {
		t.Fatalf("run %+v", r)
	}
	waitFor(t, "2 counted requests", func() bool { return e.app.Usage().Profiles["b-default"].Requests == 2 })
	if pu := e.app.Usage().Profiles["b-default"]; pu.PromptTokens != 4072 || pu.CachedTokens != 4064 || pu.OutputTokens != 128 {
		t.Fatalf("%+v", pu)
	}
	m := e.app.Metrics().Requests
	if len(m) != 2 || m[1].DecodeTokS != 342.3 || m[1].AcceptPct == nil || *m[1].AcceptPct != 100 || *m[1].ExpertHitPct != 98.3 {
		t.Fatalf("%+v", m)
	}
	waitFor(t, "monitor warning", func() bool {
		for _, ev := range e.events.find(SrcServer, supervisor.EvServer) {
			if se, ok := ev.Data.(supervisor.Event); ok && se.Server.Kind == "monitor-warn" && strings.Contains(se.Server.Message, "RAM low") {
				return true
			}
		}
		return false
	})
	e.app.StopServer()
}

// Stage 21.8: a Basalt run through the proxy: `<tool_call>` content is a tool failure (JSON and
// SSE), the record holds the launch JSON and engine "basalt"; strict marking follows the
// profile (on: marked; off: not).
func TestBasaltToolFailuresAndStrict(t *testing.T) {
	e := basaltEnv(t, "FAKE_CHAT=markup")
	if err := e.app.StartServer("b-default"); err != nil {
		t.Fatal(err)
	}
	e.waitState(t, supervisor.Ready)
	url := e.app.Status(context.Background(), false).Proxy.URL
	chat(t, url, false)
	chat(t, url, true)
	e.app.FlushFailures()
	l, ae := e.app.Failures()
	if ae != nil || len(l) != 2 || l[0].ToolName == nil || *l[0].ToolName != "shell" || !l[0].Stream || l[1].Stream {
		t.Fatalf("%+v %v", l, ae)
	}
	raw, _ := e.app.FailureRaw(l[1].ID)
	var r failures.Record
	if err := json.Unmarshal(raw, &r); err != nil {
		t.Fatal(err)
	}
	if r.Strict.Marked != 1 || !strings.Contains(r.Ini, `"models"`) || r.Args[1] != "serve" ||
		r.Versions.Engine != "basalt" || r.Versions.Ninfer != "" || r.Analysis == nil || !r.Analysis.EndMarker ||
		!strings.Contains(string(r.Request), `"strict"`) {
		t.Fatalf("%+v", r)
	}
	e.app.StopServer()

	// strict off for the profile: nothing marked
	pv, _ := e.app.Profile("b-default")
	p := pv.Profile
	p.StrictTools.Enabled = false
	if _, err := e.app.PutProfile(p.ID, p); err != nil {
		t.Fatal(err)
	}
	if err := e.app.StartServer("b-default"); err != nil {
		t.Fatal(err)
	}
	e.waitState(t, supervisor.Ready)
	chat(t, url, false)
	e.app.FlushFailures()
	l, _ = e.app.Failures()
	raw, _ = e.app.FailureRaw(l[0].ID)
	json.Unmarshal(raw, &r)
	if len(l) != 3 || r.Strict.Marked != 0 || strings.Contains(string(r.Request), `"strict"`) {
		t.Fatalf("%d records, %+v", len(l), r.Strict)
	}
	e.app.StopServer()
}

// Stage 21.11: Basalt's done line has no tool-call count (`end=stop` for a tool-call answer,
// seen with OpenCode), so a Basalt run counts the proxy's parsed tool calls (JSON and SSE);
// a ninfer run keeps the log's count only.
func TestBasaltToolCallsCounted(t *testing.T) {
	e := basaltEnv(t, "FAKE_CHAT=tools")
	if err := e.app.StartServer("b-default"); err != nil {
		t.Fatal(err)
	}
	e.waitState(t, supervisor.Ready)
	st := e.app.Status(context.Background(), false)
	chat(t, st.Proxy.URL, false)
	chat(t, st.Proxy.URL, true)
	waitFor(t, "2 requests", func() bool { return e.app.Status(context.Background(), false).Server.Run.Requests == 2 })
	st = e.app.Status(context.Background(), false)
	if st.Server.Run.ToolCalls != 4 || st.Proxy.Stats.ToolCalls != 4 || st.Proxy.Stats.ToolFailures != 0 {
		t.Fatalf("run %d, proxy %+v", st.Server.Run.ToolCalls, st.Proxy.Stats)
	}
	e.app.StopServer()

	n := newEnv(t, true)
	if err := n.app.StartServer("m-default"); err != nil {
		t.Fatal(err)
	}
	n.waitState(t, supervisor.Ready)
	n.app.onProxyEvent(proxy.Event{Type: proxy.EventToolCalls, ToolCalls: 3})
	if r := n.app.Status(context.Background(), false).Server.Run; r.ToolCalls != 0 {
		t.Fatalf("ninfer run counted proxy tool calls: %d", r.ToolCalls)
	}
	n.app.StopServer()
}

// basaltEnv is newEnv with basaltExe = the test binary copied to bin\basalt.exe and a
// "b-default" profile for a junk b.basalt.
func basaltEnv(t *testing.T, fake ...string) *env {
	e := newEnv(t, true, fake...)
	top := t.TempDir()
	exe := filepath.Join(top, "bin", "basalt.exe")
	os.MkdirAll(filepath.Dir(exe), 0o755)
	b, err := os.ReadFile(testsrv.Exe())
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(exe, b, 0o755); err != nil {
		t.Fatal(err)
	}
	patch, _ := json.Marshal(map[string]any{"basaltExe": exe})
	if _, err := e.app.UpdateSettings(context.Background(), patch); err != nil {
		t.Fatal(err)
	}
	os.WriteFile(filepath.Join(e.models, "b.basalt"), []byte("junk"), 0o644)
	p := config.DefaultProfile("b-default", "b.basalt")
	basalt.Models{}.ApplyDefaults(&p, e.models, nil)
	if _, err := e.app.CreateProfile(p); err != nil {
		t.Fatal(err)
	}
	return e
}

// Stage 21.11: the Basalt check carries `basalt.exe --version` (empty when the probe fails, the
// check still OK); CheckSettings checks a patch's paths, normalized, without saving.
func TestCheckSettingsAndBasaltVersion(t *testing.T) {
	e := basaltEnv(t)
	ctx := context.Background()
	if v := e.app.Status(ctx, false).Setup.Basalt.Version; v != testsrv.FakeBasaltVersion {
		t.Fatalf("version %q", v)
	}
	before, _ := e.store.Settings()

	exe, _ := fakeBasalt(t, false) // not a program: --version fails
	patch, _ := json.Marshal(map[string]string{"basaltExe": `"` + filepath.Dir(exe) + `"`})
	res, err := e.app.CheckSettings(ctx, patch)
	if err != nil || res.Settings.BasaltExe != exe || !res.Setup.Basalt.OK || res.Setup.Basalt.Version != "" || !res.Setup.Ready {
		t.Fatalf("%+v %v", res, err)
	}
	bad, _ := json.Marshal(map[string]string{"basaltExe": filepath.Join(t.TempDir(), "basalt.exe"), "modelsDir": "rel"})
	res, err = e.app.CheckSettings(ctx, bad)
	if err != nil || res.Setup.Basalt.OK || !strings.Contains(res.Setup.Basalt.Error, "not found") ||
		res.Setup.ModelsDir.OK || res.Setup.Ready || !res.Setup.NinferServe.OK {
		t.Fatalf("%+v %v", res, err)
	}
	_, err = e.app.CheckSettings(ctx, []byte(`{"bogus": 1}`))
	kindOf(t, err, 400, KindInvalid)
	after, _ := e.store.Settings()
	if after != before || e.app.Settings() != before {
		t.Fatalf("settings changed: %+v", after)
	}
}
