package app

import (
	"context"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"infer-hub/internal/config"
	"infer-hub/internal/engine"
	"infer-hub/internal/failures"
	"infer-hub/internal/gpu"
	"infer-hub/internal/ports"
	"infer-hub/internal/proxy"
	"infer-hub/internal/pyenv/fakepy"
	"infer-hub/internal/supervisor"
	"infer-hub/internal/testsrv"
	"infer-hub/internal/tuner"
)

func TestMain(m *testing.M) {
	fakepy.MaybeRun()
	testsrv.MaybeRun()
	os.Exit(m.Run())
}

type env struct {
	app    *App
	store  *config.Store
	models string
	events *recorder
}

type recorder struct {
	mu sync.Mutex
	ev []Event
}

func (r *recorder) add(e Event) { r.mu.Lock(); r.ev = append(r.ev, e); r.mu.Unlock() }

func (r *recorder) find(src, typ string) []Event {
	r.mu.Lock()
	defer r.mu.Unlock()
	var out []Event
	for _, e := range r.ev {
		if e.Source == src && e.Type == typ {
			out = append(out, e)
		}
	}
	return out
}

func waitFor(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(10 * time.Second)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatal("timeout waiting for " + what)
		}
		time.Sleep(10 * time.Millisecond)
	}
}

// newEnv creates an app over a temp config dir. ready: settings point at the fake server and a
// models dir with m.ninfer. fake: FAKE_* settings for the fake server.
func newEnv(t *testing.T, ready bool, fake ...string) *env {
	t.Helper()
	dir := t.TempDir()
	models := filepath.Join(dir, "models")
	os.MkdirAll(models, 0o755)
	os.WriteFile(filepath.Join(models, "m.ninfer"), []byte("x"), 0o644)
	store, err := config.Open(filepath.Join(dir, "cfg"))
	if err != nil {
		t.Fatal(err)
	}
	st := config.DefaultSettings()
	st.ProxyPort, st.ServerPort = testsrv.FreePort(t), testsrv.FreePort(t)
	for st.ServerPort == st.ProxyPort {
		st.ServerPort = testsrv.FreePort(t)
	}
	st.StartupTimeoutSec = 10
	if ready {
		st.NinferServe, st.ModelsDir = testsrv.Exe(), models
	}
	if err := store.SaveSettings(st); err != nil {
		t.Fatal(err)
	}
	e := &env{store: store, models: models, events: &recorder{}}
	e.app, err = New(Options{Store: store, Version: "test", ServeEnv: testsrv.Env(fake...),
		OnEvent: e.events.add, KillGrace: 300 * time.Millisecond,
		// not the real nvidia-smi: tests do not depend on the machine's GPU (one without power)
		GPUs: func(context.Context) ([]gpu.GPU, error) { return []gpu.GPU{{Name: "Fake GPU", TotalMiB: 16000}}, nil }})
	if err != nil {
		t.Fatal(err)
	}
	e.app.Init(context.Background())
	t.Cleanup(e.app.Shutdown)
	return e
}

func kindOf(t *testing.T, e *Error, status int, kind string) {
	t.Helper()
	if e == nil {
		t.Fatalf("want error %d %s, got nil", status, kind)
	}
	if e.Status != status || (kind != "" && e.Kind != kind) {
		t.Fatalf("want %d %s, got %d %s: %s", status, kind, e.Status, e.Kind, e.Message)
	}
}

func (e *env) waitState(t *testing.T, s supervisor.State) {
	t.Helper()
	waitFor(t, "state "+string(s), func() bool { return e.app.sup.State() == s })
}

func TestFirstRunNotReady(t *testing.T) {
	e := newEnv(t, false)
	st := e.app.Status(context.Background(), false)
	if st.Setup.Ready || st.Setup.NinferServe.Error != "not set" || st.Setup.ModelsDir.Error != "not set" {
		t.Fatalf("%+v", st.Setup)
	}
	kindOf(t, e.app.StartServer("x"), 409, KindSetup)
	_, err := e.app.Models()
	kindOf(t, err, 409, KindSetup)
	_, err = e.app.Rescan()
	kindOf(t, err, 409, KindSetup)
	if ps, err := e.app.Profiles(); err != nil || len(ps) != 0 {
		t.Fatalf("%v %v", ps, err)
	}
	if !st.Proxy.Listening { // the proxy starts even before setup
		t.Fatalf("proxy not listening: %+v", st.Proxy)
	}
}

func TestInitCreatesDefaultProfiles(t *testing.T) {
	e := newEnv(t, true)
	st := e.app.Status(context.Background(), false)
	if !st.Setup.Ready || st.Setup.NinferServe.Version != testsrv.FakeVersion || st.Setup.ModelsDir.Models != 1 {
		t.Fatalf("%+v", st.Setup)
	}
	if len(st.NewModels) != 1 || st.NewModels[0] != "m-default" {
		t.Fatalf("new models %v", st.NewModels)
	}
	ps, _ := e.app.Profiles()
	if len(ps) != 1 || !ps[0].ModelExists || !ps[0].New || ps[0].Source != config.SourceDefault {
		t.Fatalf("%+v", ps)
	}
	mr, _ := e.app.Models()
	if ms := mr.Models; len(ms) != 1 || ms[0].File != "m.ninfer" || len(ms[0].Profiles) != 1 || len(mr.Tables) != 0 {
		t.Fatalf("%+v", mr)
	}
	// a second model appears; rescan creates its default profile
	os.WriteFile(filepath.Join(e.models, "Other Model.ninfer"), []byte("x"), 0o644)
	r, err := e.app.Rescan()
	if err != nil || len(r.Created) != 1 || r.Created[0] != "other-model-default" || len(r.Models) != 2 {
		t.Fatalf("%+v %v", r, err)
	}
	if len(e.events.find(SrcApp, EvModels)) < 2 {
		t.Fatal("no models event")
	}
}

// A saved default profile is no longer new: a later rescan does not report its model again.
func TestSavedProfileIsNotNew(t *testing.T) {
	e := newEnv(t, true)
	os.Remove(filepath.Join(e.models, "m.ninfer"))
	os.WriteFile(filepath.Join(e.models, "a.ninfer"), []byte("x"), 0o644)
	os.WriteFile(filepath.Join(e.models, "b.ninfer"), []byte("x"), 0o644)
	if r, err := e.app.Rescan(); err != nil || len(r.Created) != 2 {
		t.Fatalf("%+v %v", r, err)
	}
	newIDs := func() []string {
		var ids []string
		ps, _ := e.app.Profiles()
		for _, p := range ps {
			if p.New {
				ids = append(ids, p.ID)
			}
		}
		return ids
	}
	if got := newIDs(); len(got) != 3 { // m-default (from Init), a-default, b-default
		t.Fatalf("new %v", got)
	}
	for _, id := range []string{"a-default", "b-default"} {
		p, err := e.app.Profile(id)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := e.app.PutProfile(id, p.Profile); err != nil {
			t.Fatal(err)
		}
	}
	r, err := e.app.Rescan()
	if err != nil || len(r.Created) != 0 {
		t.Fatalf("%+v %v", r, err)
	}
	if got := newIDs(); len(got) != 1 || got[0] != "m-default" {
		t.Fatalf("new %v", got)
	}
	if st := e.app.Status(context.Background(), false); len(st.NewModels) != 1 || st.NewModels[0] != "m-default" {
		t.Fatalf("status new %v", st.NewModels)
	}
}

func TestUpdateSettingsValidation(t *testing.T) {
	e := newEnv(t, false)
	ctx := context.Background()
	put := func(v any) *Error {
		b, _ := json.Marshal(v)
		_, err := e.app.UpdateSettings(ctx, b)
		return err
	}
	kindOf(t, put(map[string]any{"ninferServe": `C:\no\such\ninfer-serve.exe`}), 400, KindInvalid)
	kindOf(t, put(map[string]any{"ninferServe": `relative\ninfer-serve.exe`}), 400, KindInvalid)
	kindOf(t, put(map[string]any{"modelsDir": filepath.Join(e.models, "missing")}), 400, KindInvalid)
	kindOf(t, put(map[string]any{"modelsDir": filepath.Join(e.models, "m.ninfer")}), 400, KindInvalid)
	kindOf(t, put(map[string]any{"bogus": 1}), 400, KindInvalid)
	kindOf(t, put(map[string]any{"proxyPort": 0}), 400, KindInvalid)

	// an exe that is not ninfer-serve
	bat := filepath.Join(t.TempDir(), "other.bat")
	os.WriteFile(bat, []byte("@echo hello\r\n"), 0o644)
	err := put(map[string]any{"ninferServe": bat})
	kindOf(t, err, 400, KindInvalid)
	if !strings.Contains(err.Message, "does not look like ninfer-serve") {
		t.Fatal(err.Message)
	}

	// quotes from "Copy as path" are stripped
	b, _ := json.Marshal(map[string]any{"ninferServe": `"` + testsrv.Exe() + `"`, "modelsDir": " " + e.models + " "})
	res, err := e.app.UpdateSettings(ctx, b)
	if err != nil {
		t.Fatal(err)
	}
	if !res.Setup.Ready || res.Settings.NinferServe != testsrv.Exe() || res.Settings.ModelsDir != e.models {
		t.Fatalf("%+v", res)
	}
	if len(res.Created) != 1 {
		t.Fatalf("created %v", res.Created)
	}
	saved, _ := e.store.Settings()
	if saved.NinferServe != testsrv.Exe() {
		t.Fatalf("not saved: %+v", saved)
	}
	if len(e.events.find(SrcApp, EvSettings)) != 1 {
		t.Fatal("settings event")
	}
}

func TestProxyPortChangeRelistens(t *testing.T) {
	e := newEnv(t, true)
	newPort := testsrv.FreePort(t)
	b, _ := json.Marshal(map[string]any{"proxyPort": newPort})
	if _, err := e.app.UpdateSettings(context.Background(), b); err != nil {
		t.Fatal(err)
	}
	st := e.app.Status(context.Background(), false)
	if !st.Proxy.Listening || st.Proxy.Port != newPort || ports.IsFree(newPort) {
		t.Fatalf("%+v", st.Proxy)
	}
}

func TestProxyListenError(t *testing.T) {
	e := newEnv(t, true)
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	b, _ := json.Marshal(map[string]any{"proxyPort": ln.Addr().(*net.TCPAddr).Port})
	if _, e2 := e.app.UpdateSettings(context.Background(), b); e2 != nil {
		t.Fatal(e2)
	}
	st := e.app.Status(context.Background(), false)
	if st.Proxy.Listening || st.Proxy.Error == "" || len(e.events.find(SrcProxy, EvProxyListenErr)) != 1 {
		t.Fatalf("%+v", st.Proxy)
	}
}

func TestProfilesCRUD(t *testing.T) {
	e := newEnv(t, true)
	p := config.NewProfile("fast", "m.ninfer")
	p.Options["max-context"] = json.Number("32768")
	if _, err := e.app.CreateProfile(p); err != nil {
		t.Fatal(err)
	}
	_, err := e.app.CreateProfile(p)
	kindOf(t, err, 409, KindExists)
	got, err := e.app.Profile("fast")
	if err != nil || !got.ModelExists || got.Options["max-context"] != json.Number("32768") {
		t.Fatalf("%+v %v", got, err)
	}
	_, err = e.app.Profile("nope")
	kindOf(t, err, 404, KindNotFound)

	_, err = e.app.PutProfile("other", p)
	kindOf(t, err, 400, KindInvalid)

	bad := p
	bad.Options = map[string]any{"config": "x", "prefill-chunk": json.Number("100"), "port": json.Number("1")}
	_, err = e.app.PutProfile("fast", bad)
	kindOf(t, err, 400, KindInvalid)
	if len(err.Problems) != 2 {
		t.Fatalf("problems %v", err.Problems)
	}

	p.Name = "Fast one"
	if got, err := e.app.PutProfile("fast", p); err != nil || got.Name != "Fast one" {
		t.Fatalf("%+v %v", got, err)
	}
	if err := e.app.DeleteProfile("fast"); err != nil {
		t.Fatal(err)
	}
	kindOf(t, e.app.DeleteProfile("fast"), 404, KindNotFound)
	if n := len(e.events.find(SrcApp, EvProfiles)); n != 3 {
		t.Fatalf("profiles events %d", n)
	}
}

func TestFavorite(t *testing.T) {
	e := newEnv(t, true)
	for _, id := range []string{"a", "b"} {
		if _, err := e.app.CreateProfile(config.NewProfile(id, "m.ninfer")); err != nil {
			t.Fatal(err)
		}
	}
	n0 := len(e.events.find(SrcApp, EvProfiles))
	pv, err := e.app.SetFavorite("b", true)
	if err != nil || !pv.Favorite || !pv.ModelExists {
		t.Fatalf("%+v %v", pv, err)
	}
	if n := len(e.events.find(SrcApp, EvProfiles)); n != n0+1 {
		t.Fatalf("profiles events %d, want %d", n, n0+1)
	}
	_, err = e.app.SetFavorite("nope", true)
	kindOf(t, err, 404, KindNotFound)

	// a save from an editor copy that predates the toggle keeps the stored flag (both ways)
	stale, _ := e.app.Profile("b")
	stale.Favorite = false
	stale.Name = "B"
	if got, err := e.app.PutProfile("b", stale.Profile); err != nil || !got.Favorite || got.Name != "B" {
		t.Fatalf("stale false: %+v %v", got, err)
	}
	fav := func(id string) config.Profile {
		p := config.NewProfile(id, "m.ninfer")
		p.Favorite = true
		return p
	}
	if got, err := e.app.PutProfile("a", fav("a")); err != nil || got.Favorite {
		t.Fatalf("stale true: %+v %v", got, err)
	}
	// PUT of a new id and create (duplicate) never set it
	if got, err := e.app.PutProfile("c", fav("c")); err != nil || got.Favorite {
		t.Fatalf("put new: %+v %v", got, err)
	}
	if got, err := e.app.CreateProfile(fav("d")); err != nil || got.Favorite {
		t.Fatalf("create: %+v %v", got, err)
	}
	ps, _ := e.app.Profiles()
	var ids []string
	for _, p := range ps {
		if p.Favorite {
			ids = append(ids, p.ID)
		}
	}
	if strings.Join(ids, ",") != "b" {
		t.Fatalf("favorites %v", ids)
	}
}

func TestPreview(t *testing.T) {
	e := newEnv(t, true)
	p := config.DefaultProfile("prev", "m.ninfer")
	pv := e.app.Preview(p)
	if !pv.OK || !strings.Contains(pv.Ini, "model = "+filepath.Join(e.models, "m.ninfer")) ||
		!strings.Contains(pv.Ini, "structured-output = true") {
		t.Fatalf("%+v", pv)
	}
	if pv.IniPath != e.store.LaunchPath("prev") || pv.Argv[0] != testsrv.Exe() || !strings.Contains(pv.CommandLine, "--config") {
		t.Fatalf("%+v", pv)
	}
	if _, err := os.Stat(pv.IniPath); err == nil {
		t.Fatal("preview must not write the launch file")
	}
	p.Options["host"] = "0.0.0.0"
	if pv := e.app.Preview(p); pv.OK || len(pv.Errors) != 1 {
		t.Fatalf("%+v", pv)
	}
}

func TestCommandLine(t *testing.T) {
	got := CommandLine([]string{`C:\Program Files\n\ninfer-serve.exe`, "--config", `a"b`, ""})
	want := `"C:\Program Files\n\ninfer-serve.exe" --config "a\"b" ""`
	if got != want {
		t.Fatalf("%s", got)
	}
}

func TestCleanPath(t *testing.T) {
	for in, want := range map[string]string{
		`  "C:\x\y.exe"  `: `C:\x\y.exe`,
		`C:\x\`:            `C:\x`,
		`""`:               "",
		"":                 "",
	} {
		if got := cleanPath(in); got != want {
			t.Errorf("%q: %q", in, got)
		}
	}
}

func TestStartStopThroughProxy(t *testing.T) {
	e := newEnv(t, true)
	ch, cancel := e.app.Subscribe()
	defer cancel()
	if err := e.app.StartServer("m-default"); err != nil {
		t.Fatal(err)
	}
	if s := e.app.sup.State(); s != supervisor.Starting && s != supervisor.Ready {
		t.Fatalf("state after accept: %s", s)
	}
	kindOf(t, e.app.StartServer("m-default"), 409, supervisor.KindBusy)
	e.waitState(t, supervisor.Ready)

	st := e.app.Status(context.Background(), true)
	if st.Server.Run.ProfileID != "m-default" || st.Server.Run.Engine != "ninfer" || st.Server.Run.Context != 16384 || st.Orphan != nil {
		t.Fatalf("%+v", st.Server)
	}
	if st.Settings.LastProfileID != "m-default" {
		t.Fatal("lastProfileId not stored")
	}
	if s, _ := e.store.Settings(); s.LastProfileID != "m-default" {
		t.Fatal("lastProfileId not saved")
	}
	if _, err := os.Stat(e.store.LaunchPath("m-default")); err != nil {
		t.Fatal(err)
	}
	resp, err := http.Get(st.Proxy.URL + "/models")
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != 200 {
		t.Fatalf("proxy -> server: %d", resp.StatusCode)
	}
	if len(e.app.LogTail(100)) == 0 {
		t.Fatal("no log")
	}

	// bus: state, log and ready events; request-start lines are not forwarded as server-events
	seen := map[string]bool{}
	timeout := time.After(5 * time.Second)
	for !seen["ready"] || !seen["log"] {
		select {
		case ev := <-ch:
			seen[ev.Type] = true
			if ev.Type == supervisor.EvServer {
				if k := ev.Data.(supervisor.Event).Server.Kind; !forwardKinds[k] {
					t.Fatalf("forwarded %s", k)
				}
			}
		case <-timeout:
			t.Fatalf("events seen: %v", seen)
		}
	}

	kindOf(t, e.app.DeleteProfile("m-default"), 409, KindConflict)
	b, _ := json.Marshal(map[string]any{"serverPort": testsrv.FreePort(t)})
	_, uerr := e.app.UpdateSettings(context.Background(), b)
	kindOf(t, uerr, 409, KindConflict)

	e.app.StopServer()
	if s := e.app.sup.State(); s != supervisor.Stopped {
		t.Fatalf("state %s", s)
	}
	port := e.app.Settings().ServerPort
	waitFor(t, "server port free", func() bool { return ports.IsFree(port) })
}

func TestRestartAndKillOrphanNone(t *testing.T) {
	e := newEnv(t, true)
	if err := e.app.StartServer("m-default"); err != nil {
		t.Fatal(err)
	}
	e.waitState(t, supervisor.Ready)
	_, kerr := e.app.KillOrphan(context.Background())
	kindOf(t, kerr, 409, KindConflict)
	pid := e.app.sup.Status().PID
	if err := e.app.RestartServer(""); err != nil {
		t.Fatal(err)
	}
	e.waitState(t, supervisor.Ready)
	if e.app.sup.Status().PID == pid {
		t.Fatal("not restarted")
	}
	e.app.StopServer()
	_, kerr = e.app.KillOrphan(context.Background())
	kindOf(t, kerr, 404, supervisor.KindNoOrphan)
	if err := e.app.RestartServer(""); err != nil { // the stopped run's profile is still known
		t.Fatal(err)
	}
	e.waitState(t, supervisor.Ready)
}

// A switch (restart with another profile) that would be refused leaves the running server alone.
func TestRefusedSwitchKeepsServer(t *testing.T) {
	e := newEnv(t, true)
	if _, err := e.app.CreateProfile(config.NewProfile("gone", "gone.ninfer")); err != nil {
		t.Fatal(err)
	}
	if err := e.app.StartServer("m-default"); err != nil {
		t.Fatal(err)
	}
	e.waitState(t, supervisor.Ready)
	pid := e.app.sup.Status().PID
	kindOf(t, e.app.RestartServer("gone"), 409, KindNoModel)
	kindOf(t, e.app.RestartServer("nope"), 404, KindNotFound)
	st := e.app.sup.Status()
	if st.State != supervisor.Ready || st.PID != pid || st.Run.ProfileID != "m-default" {
		t.Fatalf("running server changed: %s pid %d (was %d) run %+v", st.State, st.PID, pid, st.Run)
	}
	e.app.StopServer()
}

// A delete waits for a start / stop in progress, so the in-use check sees the started profile.
func TestDeleteSerializedWithStart(t *testing.T) {
	e := newEnv(t, true)
	e.app.opMu.Lock() // a start holding the lock
	done := make(chan *Error, 1)
	go func() { done <- e.app.DeleteProfile("m-default") }()
	select {
	case err := <-done:
		e.app.opMu.Unlock()
		t.Fatalf("delete did not wait: %v", err)
	case <-time.After(150 * time.Millisecond):
	}
	if _, err := e.app.store.Profile("m-default"); err != nil {
		t.Fatal(err)
	}
	e.app.opMu.Unlock()
	if err := <-done; err != nil {
		t.Fatal(err)
	}
}

func TestStartErrors(t *testing.T) {
	e := newEnv(t, true)
	kindOf(t, e.app.StartServer("nope"), 404, KindNotFound)
	p := config.NewProfile("gone", "gone.ninfer")
	if _, err := e.app.CreateProfile(p); err != nil {
		t.Fatal(err)
	}
	kindOf(t, e.app.StartServer("gone"), 409, KindNoModel)
	kindOf(t, e.app.RestartServer(""), 400, KindInvalid)
}

func TestStepDownAndStartFailedEvents(t *testing.T) {
	e := newEnv(t, true, "FAKE_FIT_CONTEXT=10000")
	p := config.DefaultProfile("big", "m.ninfer")
	p.Options["max-context"] = json.Number("32768")
	p.ContextStepDown = config.StepDown{Enabled: true, Step: 8192, Min: 8192}
	if _, err := e.app.CreateProfile(p); err != nil {
		t.Fatal(err)
	}
	if err := e.app.StartServer("big"); err != nil {
		t.Fatal(err)
	}
	e.waitState(t, supervisor.Ready)
	if n := len(e.events.find(SrcServer, supervisor.EvStepDown)); n != 3 {
		t.Fatalf("step-downs %d", n)
	}
	if c := e.app.sup.Status().Run.Context; c != 8192 {
		t.Fatalf("context %d", c)
	}
	e.app.StopServer()

	// below the minimum: start-failed with kind oom
	p.ContextStepDown.Min = 16384
	e.app.PutProfile("big", p)
	if err := e.app.StartServer("big"); err != nil {
		t.Fatal(err)
	}
	e.waitState(t, supervisor.Failed)
	waitFor(t, "start-failed", func() bool { return len(e.events.find(SrcServer, EvStartFailed)) == 1 })
	f := e.events.find(SrcServer, EvStartFailed)[0].Data.(*supervisor.Error)
	if f.Kind != supervisor.KindOOM {
		t.Fatalf("%+v", f)
	}
}

func TestStopCancelsStart(t *testing.T) {
	e := newEnv(t, true, "FAKE_MODE=hang")
	if err := e.app.StartServer("m-default"); err != nil {
		t.Fatal(err)
	}
	e.app.StopServer()
	if s := e.app.sup.State(); s != supervisor.Stopped {
		t.Fatalf("state %s", s)
	}
	if n := len(e.events.find(SrcServer, EvStartFailed)); n != 0 {
		t.Fatalf("cancelled start reported as failure (%d)", n)
	}
}

func TestBus(t *testing.T) {
	var b bus
	b.subs = map[chan Event]struct{}{}
	c1, cancel1 := b.subscribe(1)
	c2, _ := b.subscribe(4)
	b.publish(Event{Type: "a"})
	b.publish(Event{Type: "b"}) // c1 full: dropped for c1 only
	if e := <-c1; e.Type != "a" {
		t.Fatal(e)
	}
	if len(c2) != 2 {
		t.Fatalf("c2 %d", len(c2))
	}
	cancel1()
	cancel1()
	if _, ok := <-c1; ok {
		t.Fatal("c1 not closed")
	}
	b.close()
	<-c2
	<-c2
	if _, ok := <-c2; ok {
		t.Fatal("c2 not closed")
	}
	c3, _ := b.subscribe(1)
	if _, ok := <-c3; ok {
		t.Fatal("subscribe after close must return a closed channel")
	}
}

func TestShutdownStopsServer(t *testing.T) {
	e := newEnv(t, true)
	ch, _ := e.app.Subscribe()
	if err := e.app.StartServer("m-default"); err != nil {
		t.Fatal(err)
	}
	e.waitState(t, supervisor.Ready)
	srvPort, proxyPort := e.app.Settings().ServerPort, e.app.Settings().ProxyPort
	e.app.Shutdown()
	waitFor(t, "ports free", func() bool { return ports.IsFree(srvPort) && ports.IsFree(proxyPort) })
	for range ch { // drained and closed
	}
}

func chat(t *testing.T, url string, stream bool, hdr ...string) {
	t.Helper()
	body := `{"model":"m","stream":` + strconv.FormatBool(stream) + `,"messages":[{"role":"user","content":"hi"}],` +
		`"tools":[{"type":"function","function":{"name":"shell","parameters":{"type":"object"}}}]}`
	req, _ := http.NewRequest("POST", url+"/chat/completions", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	for i := 0; i+1 < len(hdr); i += 2 {
		req.Header.Set(hdr[i], hdr[i+1])
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	io.ReadAll(resp.Body)
	resp.Body.Close()
}

func TestToolFailureRecords(t *testing.T) {
	e := newEnv(t, true, "FAKE_CHAT=markup")
	if err := e.app.StartServer("m-default"); err != nil {
		t.Fatal(err)
	}
	e.waitState(t, supervisor.Ready)
	url := e.app.Status(context.Background(), false).Proxy.URL
	chat(t, url, false)
	chat(t, url, true)
	chat(t, url, false, proxy.ReplayHeader, "1") // counted, not stored
	e.app.FlushFailures()

	l, ae := e.app.Failures()
	if ae != nil || len(l) != 2 {
		t.Fatalf("%+v %v", l, ae)
	}
	if !l[0].Stream || l[1].Stream || l[0].ToolName == nil || *l[0].ToolName != "shell" || l[0].ProfileID != "m-default" {
		t.Fatalf("%+v", l)
	}
	if n := len(e.events.find(SrcApp, EvFailureSaved)); n != 2 {
		t.Fatalf("%d failure-saved events", n)
	}
	if n := len(e.events.find(SrcProxy, proxy.EventToolFailure)); n != 3 {
		t.Fatalf("%d tool-failure events", n)
	}
	raw, ae := e.app.FailureRaw(l[1].ID)
	if ae != nil {
		t.Fatal(ae)
	}
	var r failures.Record
	if err := json.Unmarshal(raw, &r); err != nil {
		t.Fatal(err)
	}
	if r.Reason != "malformed structure" || len(r.ServerWarnings) == 0 || !strings.Contains(r.ServerWarnings[0], "tool markup returned as text") {
		t.Fatalf("reason %q warnings %q", r.Reason, r.ServerWarnings)
	}
	if r.Strict.Marked != 1 || len(r.Strict.ToolsNotStrict) != 0 || !strings.Contains(r.Ini, "structured-output = true") ||
		len(r.Args) == 0 || r.Versions.Runner != "test" || r.Versions.Ninfer != testsrv.FakeVersion || r.Analysis == nil {
		t.Fatalf("%+v", r)
	}
	cmd, ae := e.app.ReplayCommand(l[1].ID)
	if ae != nil || !strings.Contains(cmd, " replay ") || !strings.Contains(cmd, l[1].ID+".json") ||
		!strings.Contains(cmd, "--url "+url) {
		t.Fatal(cmd, ae)
	}
	_, ae = e.app.ReplayCommand("../settings")
	kindOf(t, ae, 404, KindNotFound)
	_, ae = e.app.FailureRaw("2026-01-01T00-00-00-000Z-1")
	kindOf(t, ae, 404, KindNotFound)

	// retention follows the settings
	if _, ae := e.app.UpdateSettings(context.Background(), []byte(`{"failuresKeep":1}`)); ae != nil {
		t.Fatal(ae)
	}
	chat(t, url, false)
	e.app.FlushFailures()
	if l, _ := e.app.Failures(); len(l) != 1 {
		t.Fatalf("%d records kept", len(l))
	}
	l, _ = e.app.Failures()
	if ae := e.app.DeleteFailure(l[0].ID); ae != nil {
		t.Fatal(ae)
	}
	kindOf(t, e.app.DeleteFailure(l[0].ID), 404, KindNotFound)
}

func TestShutdownWritesPendingFailure(t *testing.T) {
	e := newEnv(t, true, "FAKE_CHAT=markup")
	e.app.opt.FailureDelay = time.Hour
	if err := e.app.StartServer("m-default"); err != nil {
		t.Fatal(err)
	}
	e.waitState(t, supervisor.Ready)
	chat(t, e.app.Status(context.Background(), false).Proxy.URL, false)
	t0 := time.Now()
	e.app.Shutdown()
	if time.Since(t0) > 5*time.Second {
		t.Fatal("shutdown waited for the failure delay")
	}
	if l, _ := e.app.Failures(); len(l) != 1 {
		t.Fatalf("%d records after shutdown", len(l))
	}
}

func fakeGPUs(e *env) {
	e.app.opt.GPUs = func(context.Context) ([]gpu.GPU, error) {
		p, l := 200.0, 300.0 // with power: the tuner's servers must still add no energy
		return []gpu.GPU{{Index: 0, Name: "Fake GPU", TotalMiB: 16000, FreeMiB: 15000, UsedMiB: 1000, PowerW: &p, PowerLimitW: &l}}, nil
	}
}

func (e *env) waitTuner(t *testing.T) TunerState {
	t.Helper()
	waitFor(t, "tuner end", func() bool { return !e.app.TunerStatus().Running })
	return e.app.TunerStatus()
}

func TestTunerRunAndSave(t *testing.T) {
	e := newEnv(t, true, "FAKE_FIT_CONTEXT=50000", "FAKE_CTX_TRAIN=131072", "FAKE_DELAY_MS=10")
	fakeGPUs(e)
	if gs, err := e.app.GPUs(context.Background()); err != nil || len(gs) != 1 {
		t.Fatalf("%v %v", gs, err)
	}
	if _, err := e.app.SaveTunerProfile("x", ""); err == nil || err.Status != 409 {
		t.Fatalf("save without result: %v", err)
	}
	if _, err := e.app.SetFavorite("m-default", true); err != nil { // the tuned copy must not inherit it
		t.Fatal(err)
	}
	st, err := e.app.StartTuner(TunerRequest{ProfileID: "m-default",
		Options: tuner.Options{Target: tuner.TargetFast, Bench: &tuner.Bench{Enabled: true, Requests: 2}}})
	if err != nil || !st.Running || st.Options.Granularity != tuner.DefaultGranularity {
		t.Fatalf("%+v %v", st, err)
	}
	if !e.app.Status(context.Background(), false).Tuning {
		t.Fatal("status does not show tuning")
	}
	kindOf(t, e.app.StartServer("m-default"), 409, KindConflict)
	_, err = e.app.StartTuner(TunerRequest{ProfileID: "m-default"})
	kindOf(t, err, 409, KindConflict)

	s := e.waitTuner(t)
	if s.Phase != "done" || s.Error != nil || s.Result == nil || s.Result.MaxContext != 49152 ||
		s.Result.RecommendedContext != 40960 || s.Result.Spec != engine.DefaultSpec || len(s.Probes) != 6 || len(s.Bench) != 2 {
		t.Fatalf("%+v", s)
	}
	for _, typ := range []string{tuner.EvStarted, tuner.EvProbe, tuner.EvFound, tuner.EvBench, tuner.EvDone} {
		if len(e.events.find(SrcTuner, typ)) == 0 {
			t.Errorf("no %s event", typ)
		}
	}
	if u := e.app.Usage(); len(u.Profiles) != 0 || u.Run != nil { // bench requests run on the tuner's servers
		t.Fatalf("tuner requests counted: %+v", u)
	}
	pv, err := e.app.SaveTunerProfile("m-tuned", "M tuned")
	if err != nil {
		t.Fatal(err)
	}
	if pv.Source != config.SourceTuner || pv.Options["max-context"] != json.Number("40960") ||
		pv.Options["spec"] != "dspark" || pv.Measured == nil || pv.Measured.MaxContext != 49152 || pv.Measured.GPU != "Fake GPU" ||
		pv.Favorite {
		t.Fatalf("%+v %+v", pv, pv.Measured)
	}
	if e.app.TunerStatus().Saved != "m-tuned" {
		t.Fatal("saved id not recorded")
	}
	_, err = e.app.SaveTunerProfile("m-tuned", "")
	kindOf(t, err, 409, KindExists)
	// the server can start again and the tuned profile runs at the recommended context
	if err := e.app.StartServer("m-tuned"); err != nil {
		t.Fatal(err)
	}
	e.waitState(t, supervisor.Ready)
	if c := e.app.sup.Status().Run.Context; c != 40960 {
		t.Fatalf("context %d", c)
	}
	_, err = e.app.StartTuner(TunerRequest{ProfileID: "m-default"})
	kindOf(t, err, 409, KindConflict)
}

func TestTunerErrorsAndCancel(t *testing.T) {
	e := newEnv(t, true, "FAKE_MODE=hang")
	fakeGPUs(e)
	_, err := e.app.StartTuner(TunerRequest{ProfileID: "nope"})
	kindOf(t, err, 404, KindNotFound)
	_, err = e.app.StartTuner(TunerRequest{ProfileID: "m-default", Options: tuner.Options{Granularity: 100}})
	kindOf(t, err, 400, KindInvalid)
	if _, err := e.app.StartTuner(TunerRequest{ProfileID: "m-default"}); err != nil {
		t.Fatal(err)
	}
	waitFor(t, "probe start", func() bool { return e.app.TunerStatus().Context == 16384 })
	t0 := time.Now()
	s := e.app.CancelTuner()
	if s.Running || s.Phase != "failed" || s.Error == nil || s.Error.Kind != tuner.KindCancelled {
		t.Fatalf("%+v", s)
	}
	if time.Since(t0) > 5*time.Second {
		t.Fatal("cancel too slow")
	}
	if len(e.events.find(SrcTuner, tuner.EvFailed)) != 1 {
		t.Fatal("no failed event")
	}
	_, err = e.app.SaveTunerProfile("x", "")
	kindOf(t, err, 409, KindConflict)
}

func TestShutdownCancelsTuner(t *testing.T) {
	e := newEnv(t, true, "FAKE_MODE=hang")
	fakeGPUs(e)
	if _, err := e.app.StartTuner(TunerRequest{ProfileID: "m-default"}); err != nil {
		t.Fatal(err)
	}
	waitFor(t, "probe start", func() bool { return e.app.TunerStatus().Context == 16384 })
	e.app.Shutdown()
	if s := e.app.TunerStatus(); s.Running || s.Error == nil || s.Error.Kind != tuner.KindCancelled {
		t.Fatalf("%+v", s)
	}
}

func TestMemoryOptionsCatalogAndValidation(t *testing.T) {
	e := newEnv(t, true)
	keys := func(c OptionsCatalog) string {
		var ks []string
		for _, x := range c.Entries {
			ks = append(ks, x.Key)
		}
		return strings.Join(ks, ",")
	}
	ink := e.app.Catalog("Inkling-2-Mini-IQ3_S.ninfer")
	qw := e.app.Catalog("Qwen3.8-27B.ninfer")
	none := e.app.Catalog("m.ninfer")
	if ink.Family != "inkling2" || !strings.Contains(keys(ink), "loop-kv") || strings.Contains(keys(ink), "gdn-state-fp16") {
		t.Fatalf("inkling: %+v", ink)
	}
	if qw.Family != "qwen35core" || !strings.Contains(keys(qw), "gdn-state-fp16") || strings.Contains(keys(qw), "loop-kv") {
		t.Fatalf("qwen: %+v", qw)
	}
	if none.Family != "" || strings.Contains(keys(none), "loop-kv") || !strings.Contains(keys(none), "kv-dtype") {
		t.Fatalf("none: %+v", none)
	}

	// a save takes values outside the catalog with warnings (§3.6); free keys are not checked
	p := config.NewProfile("mem", "m.ninfer")
	p.Options["loop-kv"] = "last-full" // the family of m.ninfer is not known: no warning
	p.Options["kv-headroom-mib"] = json.Number("-1")
	saved, err := e.app.CreateProfile(p)
	if err != nil || len(saved.Warnings) != 1 {
		t.Fatalf("%+v %v", saved, err)
	}
	if got, err := e.app.Profile("mem"); err != nil || len(got.Warnings) != 0 || got.Options["loop-kv"] != "last-full" {
		t.Fatalf("%+v %v", got, err)
	}
	p.ID = "mem2"
	p.Options = map[string]any{"kv-headroom-mib": json.Number("512"), "cuda-graph": false, "my-free-option": "x"}
	if v, err := e.app.CreateProfile(p); err != nil || len(v.Warnings) != 0 {
		t.Fatalf("%+v %v", v, err)
	}
	pv := e.app.Preview(p)
	if !pv.OK || !strings.Contains(pv.Ini, "cuda-graph = false\n") || !strings.Contains(pv.Ini, "kv-headroom-mib = 512\n") {
		t.Fatalf("%+v", pv)
	}
}

// Stage 19.3: a model file whose name has no family hint gets its family from the manifest.
func TestFamilyFromManifest(t *testing.T) {
	e := newEnv(t, true)
	os.WriteFile(filepath.Join(e.models, "Caveling-2-Mini.ninfer"), testsrv.ModelFile("inkling2"), 0o644)
	os.WriteFile(filepath.Join(e.models, "Ternary-Bonsai.ninfer"), testsrv.ModelFile("qwen3_5_text"), 0o644)
	c := e.app.Catalog("Caveling-2-Mini.ninfer")
	if c.Family != "inkling2" {
		t.Fatalf("caveling: %+v", c)
	}
	for _, x := range c.Entries {
		if x.Key == "kv-dtype" && (x.Values[0] != "mxfp8" || strings.Contains(","+strings.Join(x.Values, ",")+",", ",fp8,")) {
			t.Fatalf("kv-dtype values %v", x.Values)
		}
	}
	if c := e.app.Catalog("Ternary-Bonsai.ninfer"); c.Family != "qwen35core" {
		t.Fatalf("bonsai: %+v", c)
	}
	if c := e.app.Catalog("missing-model.ninfer"); c.Family != "" {
		t.Fatalf("missing: %+v", c)
	}

	p := config.NewProfile("cav", "Caveling-2-Mini.ninfer")
	p.Options["kv-dtype"] = "fp8" // rejected by ninfer for Inkling 2
	if pv := e.app.Preview(p); !pv.OK || len(pv.Warnings) != 1 || !strings.Contains(pv.Warnings[0], "kv-dtype must be one of mxfp8") {
		t.Fatalf("%+v", pv)
	}
	p.Options["kv-dtype"] = "mxfp8"
	p.Options["loop-kv"] = "last-full"
	if _, err := e.app.CreateProfile(p); err != nil {
		t.Fatal(err)
	}
	if pv := e.app.Preview(p); !pv.OK || !strings.Contains(pv.Ini, "kv-dtype = mxfp8\n") {
		t.Fatalf("%+v", pv)
	}
}

func TestTunerNeedsCapWithRopeScaling(t *testing.T) {
	e := newEnv(t, true)
	fakeGPUs(e)
	os.WriteFile(filepath.Join(e.models, "Qwen3.8-27B.ninfer"), []byte("x"), 0o644)
	p := config.NewProfile("qwen-yarn", "Qwen3.8-27B.ninfer")
	p.Options["rope-yarn"] = true
	if _, err := e.app.CreateProfile(p); err != nil {
		t.Fatal(err)
	}
	_, err := e.app.StartTuner(TunerRequest{ProfileID: "qwen-yarn"})
	kindOf(t, err, 400, KindInvalid)
	if !strings.Contains(err.Message, "cap") {
		t.Fatal(err.Message)
	}
	// with a cap it starts
	if _, err := e.app.StartTuner(TunerRequest{ProfileID: "qwen-yarn", Options: tuner.Options{MaxContext: 32768}}); err != nil {
		t.Fatal(err)
	}
	e.waitTuner(t)
}

// Init removes launch files no profile uses and tuner folders a crashed run left; delete
// removes the profile's launch files (Stage 23).
func TestLaunchCleanup(t *testing.T) {
	dir := t.TempDir()
	store, err := config.Open(filepath.Join(dir, "cfg"))
	if err != nil {
		t.Fatal(err)
	}
	for _, p := range []config.Profile{config.NewProfile("n", "m.ninfer"), config.NewProfile("b", "m.basalt")} {
		if err := store.PutProfile(p); err != nil {
			t.Fatal(err)
		}
	}
	os.MkdirAll(store.LaunchDir(), 0o755)
	for _, f := range []string{"n.ini", "n.json", "b.json", "b.totals.json", "b.ini", "tuner-16384.ini", "old.ini", "old.totals.json"} {
		os.WriteFile(filepath.Join(store.LaunchDir(), f), []byte("x"), 0o644)
	}
	left := filepath.Join(store.TunerTempBase(), "tuner-123")
	os.MkdirAll(left, 0o755)
	os.WriteFile(filepath.Join(left, "tuner-16384.ini"), []byte("x"), 0o644)
	t.Cleanup(func() { os.RemoveAll(store.TunerTempBase()) })

	rec := &recorder{}
	a, err := New(Options{Store: store, Version: "test", OnEvent: rec.add})
	if err != nil {
		t.Fatal(err)
	}
	a.Init(context.Background())
	t.Cleanup(a.Shutdown)
	names := func() string {
		es, _ := os.ReadDir(store.LaunchDir())
		var out []string
		for _, e := range es {
			out = append(out, e.Name())
		}
		return strings.Join(out, " ")
	}
	if got := names(); got != "b.json b.totals.json n.ini" {
		t.Fatalf("launch after Init: %s", got)
	}
	if _, err := os.Stat(left); !os.IsNotExist(err) {
		t.Fatalf("tuner leftover: %v", err)
	}
	ev := rec.find(SrcApp, EvCleanup)
	if len(ev) != 1 || ev[0].Data.(map[string]any)["message"] != "launch folder: removed 5 unused file(s)" {
		t.Fatalf("cleanup events %+v", ev)
	}
	if e := a.DeleteProfile("b"); e != nil {
		t.Fatal(e.Message)
	}
	if got := names(); got != "n.ini" {
		t.Fatalf("launch after delete: %s", got)
	}
}
