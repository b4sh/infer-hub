package app

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"sync"
	"testing"
)

// fakeRun is an in-memory Run value.
type fakeRun struct {
	mu     sync.Mutex
	cmd    string
	ok     bool
	setErr error
	writes int
}

func (f *fakeRun) Get() (string, bool, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.cmd, f.ok, nil
}
func (f *fakeRun) Set(c string) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.setErr != nil {
		return f.setErr
	}
	f.cmd, f.ok = c, true
	f.writes++
	return nil
}
func (f *fakeRun) Delete() error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.cmd, f.ok = "", false
	f.writes++
	return nil
}

const thisCmd = `"C:\Apps\infer-hub.exe"`

func TestStartWithWindows(t *testing.T) {
	e := newEnv(t, true)
	run := &fakeRun{}
	e.app.opt.Autostart, e.app.opt.AutostartCommand = run, thisCmd
	ctx := context.Background()
	put := func(v map[string]any) (*SettingsResult, *Error) {
		b, _ := json.Marshal(v)
		return e.app.UpdateSettings(ctx, b)
	}

	if v := e.app.SettingsView(); v.StartWithWindows || v.StartWithWindowsCommand != "" || v.StartWithWindowsOther {
		t.Fatalf("absent: %+v", v)
	}
	// on
	res, err := put(map[string]any{"startWithWindows": true, "failuresKeep": 7})
	if err != nil {
		t.Fatal(err.Message)
	}
	if !run.ok || run.cmd != thisCmd || !res.StartWithWindows || res.StartWithWindowsCommand != thisCmd ||
		res.StartWithWindowsOther || res.Settings.FailuresKeep != 7 {
		t.Fatalf("on: %+v %+v", run, res)
	}
	// unchanged: no write; a patch without the field leaves it alone
	if _, err := put(map[string]any{"startWithWindows": true}); err != nil || run.writes != 1 {
		t.Fatalf("unchanged: writes %d", run.writes)
	}
	if _, err := put(map[string]any{"failuresKeep": 8}); err != nil || run.writes != 1 || !run.ok {
		t.Fatalf("no field: %+v", run)
	}
	// points elsewhere: reported, and Save with on points it to this exe
	run.cmd = `"D:\old\infer-hub.exe" --config-dir "D:\c"`
	if v := e.app.SettingsView(); !v.StartWithWindows || !v.StartWithWindowsOther || v.StartWithWindowsCommand != run.cmd {
		t.Fatalf("other: %+v", v)
	}
	run.cmd = `"c:\apps\INFER-HUB.exe" --config-dir "D:\c"` // same exe, other dir: not "other"
	if v := e.app.SettingsView(); v.StartWithWindowsOther {
		t.Fatal("same exe reported as other")
	}
	if _, err := put(map[string]any{"startWithWindows": true}); err != nil || run.cmd != thisCmd {
		t.Fatalf("refresh: %q", run.cmd)
	}
	// off
	if res, err := put(map[string]any{"startWithWindows": false}); err != nil || run.ok || res.StartWithWindows {
		t.Fatalf("off: %+v", run)
	}
	// registry error: 500 and settings.json unchanged
	run.setErr = errors.New("access denied")
	_, err = put(map[string]any{"startWithWindows": true, "failuresKeep": 9})
	kindOf(t, err, 500, "")
	if !strings.Contains(err.Message, "access denied") {
		t.Fatal(err.Message)
	}
	if st, _ := e.store.Settings(); st.FailuresKeep != 8 || e.app.Settings().FailuresKeep != 8 {
		t.Fatalf("settings saved after a registry error: %d", st.FailuresKeep)
	}
	// a bad value and an invalid setting change nothing
	run.setErr = nil
	kindOf(t, func() *Error { _, e := put(map[string]any{"startWithWindows": "yes"}); return e }(), 400, KindInvalid)
	kindOf(t, func() *Error { _, e := put(map[string]any{"startWithWindows": nil}); return e }(), 400, KindInvalid)
	kindOf(t, func() *Error { _, e := put(map[string]any{"startWithWindows": true, "proxyPort": 0}); return e }(), 400, KindInvalid)
	if run.ok {
		t.Fatal("Run value written although the settings were invalid")
	}
	// check ignores the field
	b, _ := json.Marshal(map[string]any{"startWithWindows": true})
	if _, err := e.app.CheckSettings(ctx, b); err != nil {
		t.Fatal(err.Message)
	}
}

func TestStartWithWindowsUnavailable(t *testing.T) {
	e := newEnv(t, true)
	b, _ := json.Marshal(map[string]any{"startWithWindows": true})
	_, err := e.app.UpdateSettings(context.Background(), b)
	kindOf(t, err, 400, KindInvalid)
	b, _ = json.Marshal(map[string]any{"startWithWindows": false})
	if _, err := e.app.UpdateSettings(context.Background(), b); err != nil {
		t.Fatal(err.Message)
	}
}
