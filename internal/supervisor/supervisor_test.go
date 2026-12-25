package supervisor

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"net"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"infer-hub/internal/config"
	"infer-hub/internal/ports"
	"infer-hub/internal/testsrv"
	"infer-hub/internal/winproc"
)

func TestMain(m *testing.M) {
	testsrv.MaybeRun()
	os.Exit(m.Run())
}

type rec struct {
	mu sync.Mutex
	ev []Event
}

func (r *rec) add(e Event) { r.mu.Lock(); r.ev = append(r.ev, e); r.mu.Unlock() }

func (r *rec) states() []State {
	r.mu.Lock()
	defer r.mu.Unlock()
	var out []State
	for _, e := range r.ev {
		if e.Type == EvState {
			out = append(out, e.State)
		}
	}
	return out
}

func (r *rec) count(typ string) int {
	r.mu.Lock()
	defer r.mu.Unlock()
	n := 0
	for _, e := range r.ev {
		if e.Type == typ {
			n++
		}
	}
	return n
}

type env struct {
	sup  *Supervisor
	ev   *rec
	req  Request
	args string // FAKE_ARGS_FILE
	port int
}

// setup builds a supervisor over the fake server; ctx is the profile's max-context.
func setup(t *testing.T, ctx int, fake ...string) *env {
	t.Helper()
	dir := t.TempDir()
	models := filepath.Join(dir, "models")
	os.MkdirAll(models, 0o755)
	os.WriteFile(filepath.Join(models, "m.ninfer"), []byte("x"), 0o644)
	p := config.DefaultProfile("p1", "m.ninfer")
	p.Options["max-context"] = json.Number(strconv.Itoa(ctx))
	e := &env{ev: &rec{}, args: filepath.Join(dir, "args.jsonl"), port: testsrv.FreePort(t)}
	e.sup = New(Options{ServeExe: testsrv.Exe(), Env: testsrv.Env(append(fake, "FAKE_ARGS_FILE="+e.args)...),
		OnEvent: e.ev.add, KillGrace: 300 * time.Millisecond})
	e.req = Request{Profile: p, ModelsDir: models, IniPath: filepath.Join(dir, "launch", "p1.ini"), Port: e.port,
		Timeout: 10 * time.Second, Version: "test"}
	t.Cleanup(e.sup.Stop)
	return e
}

type launchRec struct {
	Argv []string `json:"argv"`
	Ini  string   `json:"ini"`
}

func (e *env) launches(t *testing.T) []launchRec {
	t.Helper()
	f, err := os.Open(e.args)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	var out []launchRec
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		var r launchRec
		if err := json.Unmarshal(sc.Bytes(), &r); err != nil {
			t.Fatal(err)
		}
		out = append(out, r)
	}
	return out
}

func kind(t *testing.T, err error) string {
	t.Helper()
	var se *Error
	if !errors.As(err, &se) {
		t.Fatalf("not a supervisor error: %v", err)
	}
	return se.Kind
}

func waitFor(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatal("timeout waiting for " + what)
		}
		time.Sleep(10 * time.Millisecond)
	}
}

func TestStartReadyStop(t *testing.T) {
	e := setup(t, 16384, "FAKE_REQUESTS=3")
	res, err := e.sup.Start(e.req)
	if err != nil {
		t.Fatal(err)
	}
	if res.URL != "http://127.0.0.1:"+strconv.Itoa(e.port) || res.Context != 16384 || len(res.StepDowns) != 0 {
		t.Fatalf("%+v", res)
	}
	st := e.sup.Status()
	if st.State != Ready || st.PID == 0 || st.Run.ReadyAt == nil || st.Run.KVTokens != 16384 || st.Run.FreeMiB == nil {
		t.Fatalf("%+v %+v", st, st.Run)
	}
	waitFor(t, "request stats", func() bool { r := e.sup.Status().Run; return r.Requests == 3 && r.ToolMarkup == 1 })
	if r := e.sup.Status().Run; r.ToolCalls != 3 || r.LastDecodeTokS != 130 || r.MeanDecodeTokS != 120 || r.SpecAccepted != 150 || r.SpecDrafted != 300 {
		t.Fatalf("%+v", r)
	}
	if ports.IsFree(e.port) {
		t.Fatal("server not listening")
	}
	if _, err := e.sup.Start(e.req); kind(t, err) != KindBusy {
		t.Fatal(err)
	}
	e.sup.Stop()
	if st := e.sup.Status(); st.State != Stopped || st.PID != 0 || st.LastError != nil {
		t.Fatalf("%+v", st)
	}
	if !ports.IsFree(e.port) {
		t.Fatal("port still in use after stop")
	}
	if got := e.ev.states(); !slices.Equal(got, []State{Starting, Ready, Stopping, Stopped}) {
		t.Fatalf("states %v", got)
	}
	if e.ev.count(EvExit) != 1 || len(e.sup.LogTail(5)) != 5 {
		t.Fatal("exit event / log tail")
	}
	// the launch file and command line
	ls := e.launches(t)
	if len(ls) != 1 {
		t.Fatalf("%d launches", len(ls))
	}
	want := []string{"--config", e.req.IniPath, "--host", "127.0.0.1", "--port", strconv.Itoa(e.port)}
	if !slices.Equal(ls[0].Argv, want) {
		t.Fatalf("argv %v", ls[0].Argv)
	}
	for _, s := range []string{"max-context = 16384\n", "structured-output = true\n", "model = " + filepath.Join(e.req.ModelsDir, "m.ninfer")} {
		if !strings.Contains(ls[0].Ini, s) {
			t.Fatalf("ini lacks %q:\n%s", s, ls[0].Ini)
		}
	}
	// restart works after stop
	if _, err := e.sup.Restart(e.req); err != nil {
		t.Fatal(err)
	}
}

func TestStartupTimeout(t *testing.T) {
	e := setup(t, 16384, "FAKE_MODE=hang")
	e.req.Timeout = 300 * time.Millisecond
	t0 := time.Now()
	_, err := e.sup.Start(e.req)
	if kind(t, err) != KindTimeout || time.Since(t0) > 5*time.Second {
		t.Fatal(err)
	}
	st := e.sup.Status()
	if st.State != Failed || st.LastError.Kind != KindTimeout || st.PID != 0 {
		t.Fatalf("%+v", st)
	}
	if e.ev.count(EvExit) != 1 {
		t.Fatal("process not reaped")
	}
}

func TestFatalAndExit(t *testing.T) {
	e := setup(t, 16384, "FAKE_MODE=fatal")
	_, err := e.sup.Start(e.req)
	if kind(t, err) != KindFatal || !strings.Contains(err.Error(), "cannot open model file") {
		t.Fatal(err)
	}
	// the reason, not "startup failed | …", unless that is all there is (Stage 42.5)
	for mode, want := range map[string]string{"refused": "Muse Glimmer is dense: it takes no expert options",
		"startup-failed": "startup failed | starting engine | 99.3 ms"} {
		e = setup(t, 16384, "FAKE_MODE="+mode)
		_, err = e.sup.Start(e.req)
		if kind(t, err) != KindFatal || err.(*Error).Message != want || e.sup.Status().LastError.Message != want {
			t.Fatalf("%s: %v", mode, err)
		}
	}
	// an argument error (no ERROR line) is the startup error, not "exited with code 2"
	e = setup(t, 16384, "FAKE_MODE=arg-error")
	_, err = e.sup.Start(e.req)
	if kind(t, err) != KindFatal || err.(*Error).Message != "--spec mtp requires --draft-tokens in [1,15]" {
		t.Fatal(err)
	}
	e.sup.SetServeExe(filepath.Join(t.TempDir(), "no-such-ninfer-serve.exe"))
	if _, err := e.sup.Start(e.req); kind(t, err) != KindSpawn {
		t.Fatal(err)
	}
}

func TestCrashAfterReady(t *testing.T) {
	e := setup(t, 16384, "FAKE_MODE=crash-after-ready")
	if _, err := e.sup.Start(e.req); err != nil {
		t.Fatal(err)
	}
	waitFor(t, "failed", func() bool { return e.sup.State() == Failed })
	if st := e.sup.Status(); st.LastError.Kind != KindCrashed || !strings.Contains(st.LastError.Message, "code 3") {
		t.Fatalf("%+v", st.LastError)
	}
}

func TestStopDuringStart(t *testing.T) {
	e := setup(t, 16384, "FAKE_MODE=hang")
	errc := make(chan error, 1)
	go func() { _, err := e.sup.Start(e.req); errc <- err }()
	waitFor(t, "spawn", func() bool { return e.ev.count(EvSpawn) == 1 })
	e.sup.Stop()
	if err := <-errc; kind(t, err) != KindStopped {
		t.Fatal(err)
	}
	if st := e.sup.Status(); st.State != Stopped || st.LastError != nil || st.PID != 0 {
		t.Fatalf("%+v", st)
	}
	if got := e.ev.states(); !slices.Equal(got, []State{Starting, Stopping, Stopped}) {
		t.Fatalf("states %v", got)
	}
}

// Request.Ctx: a cancel before Start fails the start at once; a cancel while ready stops the
// server; a later run is not tied to an earlier run's context.
func TestRequestCtx(t *testing.T) {
	e := setup(t, 16384, "FAKE_MODE=hang")
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	e.req.Ctx = ctx
	t0 := time.Now()
	if _, err := e.sup.Start(e.req); kind(t, err) != KindStopped {
		t.Fatal(err)
	}
	if d := time.Since(t0); d > 5*time.Second {
		t.Fatalf("cancelled start took %s", d)
	}

	e = setup(t, 16384)
	ctx, cancel = context.WithCancel(context.Background())
	e.req.Ctx = ctx
	if _, err := e.sup.Start(e.req); err != nil {
		t.Fatal(err)
	}
	cancel()
	waitFor(t, "stopped", func() bool { return e.sup.State() == Stopped })
	if !ports.IsFree(e.port) {
		t.Fatal("port still in use after cancel")
	}
	e.req.Ctx = nil
	if _, err := e.sup.Start(e.req); err != nil {
		t.Fatal(err)
	}
	time.Sleep(200 * time.Millisecond)
	if st := e.sup.State(); st != Ready {
		t.Fatalf("second run %s", st)
	}
}

func TestPortBusy(t *testing.T) {
	e := setup(t, 16384)
	l, err := net.Listen("tcp", "127.0.0.1:"+strconv.Itoa(e.port))
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	_, err = e.sup.Start(e.req)
	if kind(t, err) != KindPortBusy || e.ev.count(EvSpawn) != 0 {
		t.Fatal(err)
	}
	if runtime.GOOS == "windows" {
		se := err.(*Error)
		if se.Owner == nil || se.Owner.PID != os.Getpid() || !strings.Contains(se.Message, "PID "+strconv.Itoa(os.Getpid())) {
			t.Fatalf("%+v %+v", se, se.Owner)
		}
	}
}

func TestInvalidProfile(t *testing.T) {
	e := setup(t, 16384)
	e.req.Profile.Options["--Port"] = json.Number("100")
	_, err := e.sup.Start(e.req)
	if kind(t, err) != KindInvalidProfile || len(err.(*Error).Problems) == 0 || e.ev.count(EvSpawn) != 0 {
		t.Fatal(err)
	}
	if _, statErr := os.Stat(e.req.IniPath); statErr == nil {
		t.Fatal("ini written for an invalid profile")
	}
}

// §3.6: what the runner only warns about starts, with the options as given; a context that is
// not a whole number is the engine's to decide, so there is no step-down.
func TestStartWithWarnings(t *testing.T) {
	e := setup(t, 16384)
	e.req.Profile.Options = map[string]any{"Prefill_Chunk": json.Number("100"), "max-context": json.Number("1.5"), "my-flag": "x"}
	if _, err := e.sup.Start(e.req); err != nil {
		t.Fatal(err)
	}
	ini := e.launches(t)[0].Ini
	for _, l := range []string{"prefill-chunk = 100\n", "max-context = 1.5\n", "my-flag = x\n"} {
		if !strings.Contains(ini, l) {
			t.Fatalf("ini lacks %q:\n%s", l, ini)
		}
	}
	if o := e.sup.Status().Run.Options; o["prefill-chunk"] != json.Number("100") {
		t.Fatalf("run options %v", o)
	}
}

func contexts(t *testing.T, e *env) []string {
	var out []string
	for _, l := range e.launches(t) {
		for _, line := range strings.Split(l.Ini, "\n") {
			if v, ok := strings.CutPrefix(line, "max-context = "); ok {
				out = append(out, v)
			}
		}
	}
	return out
}

func TestStepDownSequence(t *testing.T) {
	e := setup(t, 40960, "FAKE_FIT_CONTEXT=20000")
	res, err := e.sup.Start(e.req)
	if err != nil {
		t.Fatal(err)
	}
	if res.Context != 16384 || res.InitialContext != 40960 || len(res.StepDowns) != 3 {
		t.Fatalf("%+v", res)
	}
	for i, from := range []int{40960, 32768, 24576} {
		sd := res.StepDowns[i]
		if sd.From != from || sd.To != from-8192 || sd.ShortMiB == nil {
			t.Fatalf("step %d: %+v", i, sd)
		}
	}
	if got := contexts(t, e); !slices.Equal(got, []string{"40960", "32768", "24576", "16384"}) {
		t.Fatalf("ini contexts %v", got)
	}
	if b, _ := os.ReadFile(e.req.IniPath); !strings.Contains(string(b), "max-context = 16384\n") {
		t.Fatalf("final ini:\n%s", b)
	}
	if st := e.sup.Status(); st.Run.Context != 16384 || st.Run.InitialContext != 40960 || len(st.Run.StepDowns) != 3 {
		t.Fatalf("%+v", st.Run)
	}
	if e.ev.count(EvStepDown) != 3 || e.ev.count(EvSpawn) != 4 {
		t.Fatal("events")
	}
	// the stored profile is untouched
	if e.req.Profile.Options["max-context"] != json.Number("40960") {
		t.Fatal("profile modified")
	}
}

// A profile without max-context gets none in the launch file (as the preview shows), until a
// step-down needs an explicit value.
func TestNoMaxContextNotWritten(t *testing.T) {
	e := setup(t, 0)
	delete(e.req.Profile.Options, "max-context")
	res, err := e.sup.Start(e.req)
	if err != nil {
		t.Fatal(err)
	}
	if res.Context != DefaultContext {
		t.Fatalf("%+v", res)
	}
	ls := e.launches(t)
	if len(ls) != 1 || strings.Contains(ls[0].Ini, "max-context") {
		t.Fatalf("launches %+v", ls)
	}
	e.sup.Stop()

	// a step-down from the assumed default writes the lowered value
	e = setup(t, 0, "FAKE_FIT_CONTEXT=6000")
	delete(e.req.Profile.Options, "max-context")
	e.req.Profile.ContextStepDown = config.StepDown{Enabled: true, Step: 4096, Min: 4096}
	res, err = e.sup.Start(e.req)
	if err != nil {
		t.Fatal(err)
	}
	if got := contexts(t, e); res.Context != 4096 || len(e.launches(t)) != 2 || !slices.Equal(got, []string{"4096"}) {
		t.Fatalf("%+v contexts %q", res, got)
	}
}

func TestStepDownMinReached(t *testing.T) {
	e := setup(t, 24576, "FAKE_FIT_CONTEXT=10000")
	_, err := e.sup.Start(e.req)
	if kind(t, err) != KindOOM || !strings.Contains(err.Error(), "even at 16384 tokens (minimum 16384)") || err.(*Error).OOM == nil {
		t.Fatal(err)
	}
	if got := contexts(t, e); !slices.Equal(got, []string{"24576", "16384"}) {
		t.Fatalf("%v", got)
	}
	if st := e.sup.Status(); st.State != Failed || st.LastError.Kind != KindOOM {
		t.Fatalf("%+v", st)
	}
}

func TestStepDownDisabled(t *testing.T) {
	e := setup(t, 24576, "FAKE_FIT_CONTEXT=10000")
	e.req.Profile.ContextStepDown.Enabled = false
	_, err := e.sup.Start(e.req)
	if kind(t, err) != KindOOM || !strings.Contains(err.Error(), "step-down disabled") {
		t.Fatal(err)
	}
	if got := contexts(t, e); !slices.Equal(got, []string{"24576"}) {
		t.Fatalf("%v", got)
	}
}

func TestOOMWithoutExitIsKilled(t *testing.T) {
	e := setup(t, 16384, "FAKE_MODE=oom-no-exit")
	t0 := time.Now()
	_, err := e.sup.Start(e.req)
	if kind(t, err) != KindOOM || time.Since(t0) > 5*time.Second {
		t.Fatal(err)
	}
}

func TestOrphan(t *testing.T) {
	port := testsrv.FreePort(t)
	p := testsrv.Start(t, []string{"--port", strconv.Itoa(port)})
	if !p.WaitFor(regexpListening, 5*time.Second) {
		t.Fatal(p.Output())
	}
	ctx := context.Background()

	foreign := New(Options{}) // engine images only: the test binary is not one
	if o, err := foreign.Orphan(ctx, port); o != nil || err != nil {
		t.Fatalf("%+v %v", o, err)
	}
	if _, err := foreign.KillOrphan(ctx, port); kind(t, err) != KindNoOrphan {
		t.Fatal(err)
	}

	sup := New(Options{OrphanImage: filepath.Base(testsrv.Exe())})
	o, err := sup.Orphan(ctx, port)
	if err != nil || o == nil || o.PID != p.Cmd.Process.Pid {
		t.Fatalf("%+v %v", o, err)
	}
	if _, err := sup.KillOrphan(ctx, port); err != nil {
		t.Fatal(err)
	}
	if p.Exit(5*time.Second) == -1 || !ports.IsFree(port) {
		t.Fatal("orphan still running")
	}
	if o, err := sup.Orphan(ctx, port); o != nil || err != nil {
		t.Fatal("free port reported as orphan")
	}
}

// Without Options.OrphanImage both engines' servers count as orphans, nothing else does.
func TestOrphanImages(t *testing.T) {
	s := New(Options{})
	for img, want := range map[string]bool{"ninfer-serve.exe": true, "BASALT.EXE": true, "python.exe": false, "": false} {
		if got := s.orphanImage(img); got != want {
			t.Errorf("%q: %v", img, got)
		}
	}
	s = New(Options{OrphanImage: "x.exe"})
	if !s.orphanImage("X.exe") || s.orphanImage("basalt.exe") {
		t.Fatal("OrphanImage not exclusive")
	}
}

// Basalt's listener is a python.exe (seen on Basalt v0.7.1: basalt.exe → python.exe →
// python.exe [listens] → basalt.exe); the orphan offered is the launcher basalt.exe at the top.
// Another Python program on the port is not an orphan.
func TestServerRoot(t *testing.T) {
	s := New(Options{})
	tree := []winproc.Process{ // the app (7480) is gone
		{PID: 11596, ParentPID: 7480, Image: "basalt.exe"},
		{PID: 15212, ParentPID: 11596, Image: "python.exe"},
		{PID: 9764, ParentPID: 15212, Image: "python.exe"},
		{PID: 11716, ParentPID: 9764, Image: "basalt.exe"},
	}
	py := ports.Owner{PID: 9764, Image: "python.exe"}
	for name, c := range map[string]struct {
		owner ports.Owner
		procs []winproc.Process
		root  int
		ok    bool
	}{
		"basalt tree":         {py, tree, 11596, true},
		"app alive":           {py, append(tree, winproc.Process{PID: 7480, ParentPID: 1, Image: "infer-hub.exe"}), 11596, true},
		"launcher gone":       {py, tree[1:], 15212, true},
		"engine listens":      {ports.Owner{PID: 11716, Image: "basalt.exe"}, tree, 11716, true},
		"ninfer":              {ports.Owner{PID: 5, Image: "ninfer-serve.exe"}, nil, 5, true},
		"plain python":        {ports.Owner{PID: 20, Image: "python.exe"}, []winproc.Process{{PID: 20, ParentPID: 3, Image: "python.exe"}, {PID: 3, ParentPID: 1, Image: "cmd.exe"}}, 0, false},
		"python under python": {ports.Owner{PID: 21, Image: "Python.exe"}, []winproc.Process{{PID: 21, ParentPID: 22, Image: "python.exe"}, {PID: 22, ParentPID: 21, Image: "python.exe"}}, 0, false},
		"other image":         {ports.Owner{PID: 30, Image: "node.exe"}, tree, 0, false},
	} {
		root, ok := s.serverRoot(c.owner, c.procs)
		if ok != c.ok || (ok && root.PID != c.root) {
			t.Errorf("%s: %+v %v", name, root, ok)
		}
	}
}

func TestOwnServerIsNotAnOrphan(t *testing.T) {
	e := setup(t, 16384)
	e.sup.opt.OrphanImage = filepath.Base(testsrv.Exe())
	if _, err := e.sup.Start(e.req); err != nil {
		t.Fatal(err)
	}
	if o, err := e.sup.Orphan(context.Background(), e.port); o != nil || err != nil {
		t.Fatalf("%+v %v", o, err)
	}
}

func TestReadLines(t *testing.T) {
	long := strings.Repeat("a", 200<<10)
	var got []string
	readLines(strings.NewReader("one\r\n"+long+"\ntwo\n\nlast"), func(s string) { got = append(got, s) })
	if len(got) != 5 || got[0] != "one" || len(got[1]) != maxLine || got[2] != "two" || got[3] != "" || got[4] != "last" {
		t.Fatalf("%d lines, %q", len(got), got[0])
	}
}

func TestLogRing(t *testing.T) {
	s := New(Options{})
	for i := range logLines + 5 {
		s.addLog(strconv.Itoa(i))
	}
	tail := s.LogTail(3)
	if !slices.Equal(tail, []string{strconv.Itoa(logLines + 2), strconv.Itoa(logLines + 3), strconv.Itoa(logLines + 4)}) {
		t.Fatalf("%v", tail)
	}
	if len(s.LogTail(-1)) != logLines || s.LogTail(-1)[0] != "5" {
		t.Fatal("full ring")
	}
}

var regexpListening = regexp.MustCompile(`listening on`)

// Request.Prepare (Stage 22.5): runs before the first attempt with Run.Step set, its lines go
// to the log, its time does not count against the timeout, its error fails the start, Stop
// cancels it.
func TestPrepare(t *testing.T) {
	e := setup(t, 16384)
	e.req.Timeout = 2 * time.Second
	var sawStep string
	e.req.Prepare = func(ctx context.Context, log func(string)) (string, error) {
		sawStep = e.sup.Status().Run.Step
		log("Collecting jinja2")
		time.Sleep(2500 * time.Millisecond) // longer than Timeout
		return `C:\venv\Scripts\python.exe`, nil
	}
	if _, err := e.sup.Start(e.req); err != nil {
		t.Fatal(err)
	}
	st := e.sup.Status()
	if sawStep != PrepareStep || st.Run.Step != "" || !slices.Contains(e.sup.LogTail(-1), "Collecting jinja2") || e.ev.count(EvStep) != 2 {
		t.Fatalf("step %q, run %+v, steps %d", sawStep, st.Run, e.ev.count(EvStep))
	}
	e.sup.Stop()

	e = setup(t, 16384)
	e.req.Prepare = func(context.Context, func(string)) (string, error) {
		return "", errors.New("ERROR: No matching distribution found for numpy==2.5.3")
	}
	_, err := e.sup.Start(e.req)
	if kind(t, err) != KindPrepare || !strings.Contains(err.Error(), "No matching distribution") {
		t.Fatal(err)
	}
	if st := e.sup.Status(); st.State != Failed || st.LastError.Kind != KindPrepare || e.ev.count(EvSpawn) != 0 {
		t.Fatalf("%+v", st)
	}

	e = setup(t, 16384)
	started, cancelled := make(chan struct{}), make(chan struct{})
	e.req.Prepare = func(ctx context.Context, _ func(string)) (string, error) {
		close(started)
		<-ctx.Done()
		close(cancelled)
		return "", ctx.Err()
	}
	errc := make(chan error, 1)
	go func() { _, err := e.sup.Start(e.req); errc <- err }()
	<-started
	e.sup.Stop()
	if err := <-errc; kind(t, err) != KindStopped {
		t.Fatal(err)
	}
	<-cancelled
	if st := e.sup.Status(); st.State != Stopped || st.LastError != nil || e.ev.count(EvSpawn) != 0 {
		t.Fatalf("%+v", st)
	}
}
