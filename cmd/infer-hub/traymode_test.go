package main

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"testing"
	"time"

	"infer-hub/internal/app"
	"infer-hub/internal/supervisor"
	"infer-hub/internal/testsrv"
	"infer-hub/internal/tray"
	"infer-hub/internal/winproc"
)

func TestWantsConsole(t *testing.T) {
	for _, c := range []struct {
		args []string
		want bool
	}{
		{nil, false},
		{[]string{"--start", "x", "--no-browser"}, false},
		{[]string{"--console"}, true},
		{[]string{"-console", "--start", "x"}, true},
		{[]string{"--console=true"}, true},
		{[]string{"--version"}, true},
		{[]string{"-h"}, true},
		{[]string{"--help"}, true},
		{[]string{"replay", "abc"}, true},
		{[]string{"--start", "replay"}, false},
		{[]string{"--start", "console"}, false},
		{[]string{"--start", "--console"}, false},
		{[]string{"--config-dir", "version"}, false},
		{[]string{"--config-dir=x", "--version"}, true},
		{[]string{"--console=false"}, false},
		{[]string{"--console=1"}, true},
		{[]string{"--no-browser", "help"}, false},
	} {
		if got := wantsConsole(c.args); got != c.want {
			t.Errorf("%q: %v", c.args, got)
		}
	}
	if o, err := parseFlags([]string{"--console"}, &syncBuf{}); err != nil || !o.console {
		t.Fatalf("parse --console: %+v %v", o, err)
	}
}

type recorder struct {
	mu   sync.Mutex
	urls []string
}

func (r *recorder) open(u string) error {
	r.mu.Lock()
	r.urls = append(r.urls, u)
	r.mu.Unlock()
	return nil
}
func (r *recorder) get() []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	return append([]string(nil), r.urls...)
}

// startApp runs runApp in the background; stop cancels it and returns the exit code.
func startApp(t *testing.T, dir string, o cliOptions, h hooks) (out *syncBuf, stop func() int) {
	t.Helper()
	out = &syncBuf{}
	errOut := &syncBuf{}
	o.configDir = dir
	ctx, cancel := context.WithCancel(context.Background())
	code := make(chan int, 1)
	go func() { code <- runApp(ctx, o, out, errOut, h) }()
	waitOut(t, out, "UI: http://")
	return out, func() int {
		cancel()
		select {
		case c := <-code:
			return c
		case <-time.After(10 * time.Second):
			t.Fatal("runApp did not return")
			return -1
		}
	}
}

func TestSecondInstanceForwards(t *testing.T) {
	dir, _ := readySettings(t)
	os.WriteFile(filepath.Join(dir, instanceFile), []byte(`{"pid":1,"url":"http://stale/"}`), 0o644)
	out, stop := startApp(t, dir, cliOptions{uiPort: 0, noBrowser: true}, hooks{serveEnv: testsrv.Env()})
	in, err := readInstance(dir)
	if err != nil || in.PID != os.Getpid() || !strings.Contains(out.String(), "UI: "+in.URL) {
		t.Fatalf("instance file %+v %v (stale one not replaced?)", in, err)
	}

	var rec recorder
	var errOut syncBuf
	c := runApp(context.Background(), cliOptions{uiPort: 0, configDir: dir, start: "m-default"}, &syncBuf{}, &errOut,
		hooks{openBrowser: rec.open})
	if c != 0 || len(rec.get()) != 1 || rec.get()[0] != in.URL || !strings.Contains(errOut.String(), "already running") {
		t.Fatalf("second start: exit %d, opened %v, %s", c, rec.get(), errOut.String())
	}
	waitOut(t, out, "server ready on") // started in the first instance

	errOut = syncBuf{}
	if c := runApp(context.Background(), cliOptions{uiPort: 0, configDir: dir, noBrowser: true, start: "nope"}, &syncBuf{}, &errOut, hooks{}); c != 1 ||
		!strings.Contains(errOut.String(), `cannot start "nope"`) {
		t.Fatalf("bad forwarded start: exit %d: %s", c, errOut.String())
	}

	if c := stop(); c != 0 {
		t.Fatalf("exit %d", c)
	}
	if _, err := os.Stat(filepath.Join(dir, instanceFile)); !os.IsNotExist(err) {
		t.Fatal("instance file left after exit")
	}
	// a different config dir is a separate instance
	_, stop2 := startApp(t, t.TempDir(), cliOptions{uiPort: 0, noBrowser: true}, hooks{})
	stop2()
}

func TestSecondInstanceNoAnswer(t *testing.T) {
	dir := t.TempDir()
	m, err := winproc.AcquireMutex(winproc.MutexName(dir))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Release()
	old := instanceWait
	instanceWait = 300 * time.Millisecond
	defer func() { instanceWait = old }()
	var errOut syncBuf
	if c := runApp(context.Background(), cliOptions{uiPort: 0, configDir: dir, noBrowser: true}, &syncBuf{}, &errOut, hooks{}); c != 1 ||
		!strings.Contains(errOut.String(), "does not answer") {
		t.Fatalf("exit %d: %s", c, errOut.String())
	}
}

// A second start ignores an instance.json of a process that is gone (left by a crash while the
// new holder of the lock is still in Init) and waits for the live instance's file.
func TestSecondInstanceIgnoresStaleFile(t *testing.T) {
	dir := t.TempDir()
	m, err := winproc.AcquireMutex(winproc.MutexName(dir))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Release()
	dead := winproc.HideWindow(exec.Command("cmd", "/c", "exit"))
	if err := dead.Run(); err != nil {
		t.Fatal(err)
	}
	stale := fmt.Sprintf(`{"pid":%d,"url":"http://stale/"}`, dead.Process.Pid)
	if err := os.WriteFile(filepath.Join(dir, instanceFile), []byte(stale), 0o644); err != nil {
		t.Fatal(err)
	}
	old := instanceWait
	defer func() { instanceWait = old }()

	instanceWait = 300 * time.Millisecond
	var rec recorder
	var errOut syncBuf
	if c := runApp(context.Background(), cliOptions{uiPort: 0, configDir: dir}, &syncBuf{}, &errOut, hooks{openBrowser: rec.open}); c != 1 ||
		len(rec.get()) != 0 || !strings.Contains(errOut.String(), "left over") {
		t.Fatalf("stale only: exit %d, opened %v: %s", c, rec.get(), errOut.String())
	}

	instanceWait = 10 * time.Second
	go func() {
		time.Sleep(300 * time.Millisecond) // the live instance finishes its Init
		writeInstance(dir, "http://127.0.0.1:1/")
	}()
	errOut = syncBuf{}
	if c := runApp(context.Background(), cliOptions{uiPort: 0, configDir: dir}, &syncBuf{}, &errOut, hooks{openBrowser: rec.open}); c != 0 ||
		len(rec.get()) != 1 || rec.get()[0] != "http://127.0.0.1:1/" {
		t.Fatalf("live: exit %d, opened %v: %s", c, rec.get(), errOut.String())
	}
}

// The holder of the lock removes a leftover instance.json before its Init.
func TestStaleInstanceFileRemovedOnLock(t *testing.T) {
	dir, _ := readySettings(t)
	os.WriteFile(filepath.Join(dir, instanceFile), []byte(`{"pid":1,"url":"http://stale/"}`), 0o644)
	gone := make(chan bool, 1)
	_, stop := startApp(t, dir, cliOptions{uiPort: 0, noBrowser: true}, hooks{
		serveEnv: testsrv.Env(),
		beforeInit: func() {
			_, err := os.Stat(filepath.Join(dir, instanceFile))
			gone <- os.IsNotExist(err)
		},
	})
	defer stop()
	if !<-gone {
		t.Fatal("stale instance.json still there at Init")
	}
}

func labelsOf(items []tray.Item) string {
	var l []string
	for _, it := range items {
		if !it.Separator {
			l = append(l, it.Label)
		}
	}
	return strings.Join(l, "|")
}

func waitState(t *testing.T, a *app.App, id string, st supervisor.State) {
	t.Helper()
	deadline := time.Now().Add(10 * time.Second)
	for {
		s := a.Status(context.Background(), false).Server
		if s.State == st && (id == "" || s.Run != nil && s.Run.ProfileID == id) {
			return
		}
		if time.Now().After(deadline) {
			t.Fatalf("want %s %s, have %+v", id, st, s)
		}
		time.Sleep(20 * time.Millisecond)
	}
}

func TestTrayControl(t *testing.T) {
	dir, st := readySettings(t)
	os.WriteFile(filepath.Join(st.ModelsDir, "n.ninfer"), []byte("x"), 0o644)
	ctlc := make(chan *trayCtl, 1)
	var rec recorder
	quit := make(chan struct{})
	var quitOnce sync.Once
	h := hooks{serveEnv: testsrv.Env(), logDate: true, onReady: func(a *app.App, dir, url string, con *console) func() {
		ctlc <- &trayCtl{a: a, dir: dir, url: url, con: con, open: rec.open, quit: func() { quitOnce.Do(func() { close(quit) }) }}
		return func() {}
	}}
	out, stop := startApp(t, dir, cliOptions{uiPort: 0, noBrowser: true}, h)
	c := <-ctlc
	if got := labelsOf(c.menu()); got != "Open UI|No favorite profiles|Open log|Open config folder|Quit" {
		t.Fatal(got)
	}
	for _, id := range []string{"m-default", "n-default"} {
		if _, e := c.a.SetFavorite(id, true); e != nil {
			t.Fatal(e.Message)
		}
	}
	if got := labelsOf(c.menu()); got != "Open UI|Start m|Start n|Open log|Open config folder|Quit" {
		t.Fatal(got)
	}
	if tip := c.tooltip(); tip != "infer-hub – idle" {
		t.Fatal(tip)
	}
	if c.serving() {
		t.Fatal("serving while idle")
	}
	c.do(tray.Action{Kind: tray.OpenUI})
	if u := rec.get(); len(u) != 1 || u[0] != c.url {
		t.Fatalf("open UI: %v", u)
	}
	c.do(tray.Action{Kind: tray.Start, ProfileID: "m-default"})
	waitState(t, c.a, "m-default", supervisor.Ready)
	if got := labelsOf(c.menu()); got != "Open UI|Stop m|Start n|Open log|Open config folder|Quit" {
		t.Fatal(got)
	}
	if tip := c.tooltip(); tip != "infer-hub – m: ready" {
		t.Fatal(tip)
	}
	if !c.serving() {
		t.Fatal("not serving while ready")
	}
	c.do(tray.Action{Kind: tray.Start, ProfileID: "n-default"}) // switch
	waitState(t, c.a, "n-default", supervisor.Ready)
	c.do(tray.Action{Kind: tray.Stop, ProfileID: "n-default"})
	waitState(t, c.a, "", supervisor.Stopped)
	if c.serving() {
		t.Fatal("serving after stop")
	}
	c.do(tray.Action{Kind: tray.Start, ProfileID: "missing"})
	waitOut(t, out, "tray: ")
	if !regexpDated.MatchString(out.String()) {
		t.Fatalf("no dated lines:\n%s", out.String())
	}
	c.do(tray.Action{Kind: tray.Start, ProfileID: "m-default"})
	waitState(t, c.a, "m-default", supervisor.Ready)
	c.do(tray.Action{Kind: tray.Quit})
	select {
	case <-quit:
	case <-time.After(time.Second):
		t.Fatal("Quit did not call quit")
	}
	// Quit cancels the app context: the same path as stop()
	if code := stop(); code != 0 {
		t.Fatalf("exit %d", code)
	}
	if !strings.Contains(out.String(), "server stopped") {
		t.Fatalf("server not stopped on quit:\n%s", out.String())
	}
}

var regexpDated = regexp.MustCompile(`(?m)^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d `)

// testGUIExe runs the built GUI-subsystem exe in tray mode: it logs to the config dir, a second
// start hands over to the first and exits 0; --console and -h keep redirected output.
func testGUIExe(t *testing.T, exe string) {
	dir := t.TempDir()
	first := exec.Command(exe, "--config-dir", dir, "--no-browser", "--ui-port", "0")
	if err := first.Start(); err != nil {
		t.Fatal(err)
	}
	defer first.Process.Kill()
	var in instanceInfo
	deadline := time.Now().Add(15 * time.Second)
	for {
		var err error
		if in, err = readInstance(dir); err == nil {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("tray-mode exe wrote no %s: %v", instanceFile, err)
		}
		time.Sleep(50 * time.Millisecond)
	}
	if in.PID != first.Process.Pid {
		t.Fatalf("instance pid %d, want %d", in.PID, first.Process.Pid)
	}
	second := exec.Command(exe, "--config-dir", dir, "--no-browser")
	if err := second.Run(); err != nil {
		t.Fatalf("second start: %v", err)
	}
	log, _ := os.ReadFile(filepath.Join(dir, logName))
	if !regexpDated.Match(log) || !strings.Contains(string(log), "UI: "+in.URL) {
		t.Fatalf("log:\n%s", log)
	}
	// --console with redirected output keeps the pipes
	out, err := exec.Command(exe, "--console", "--version").Output()
	if err != nil || strings.TrimSpace(string(out)) != "infer-hub 9.8.7-test" {
		t.Fatalf("--console --version: %q %v", out, err)
	}
	var stderr strings.Builder
	h := exec.Command(exe, "-h")
	h.Stderr = &stderr
	if err := h.Run(); err != nil || !strings.Contains(stderr.String(), "--console") {
		t.Fatalf("-h: %v %q", err, stderr.String())
	}
}
