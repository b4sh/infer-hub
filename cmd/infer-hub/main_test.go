package main

import (
	"bytes"
	"context"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"infer-hub/internal/config"
	"infer-hub/internal/ports"
	"infer-hub/internal/testsrv"
)

func TestMain(m *testing.M) {
	testsrv.MaybeRun()
	os.Exit(m.Run())
}

func TestRunVersion(t *testing.T) {
	var out, errOut bytes.Buffer
	if code := run([]string{"--version"}, &out, &errOut); code != 0 {
		t.Fatalf("exit %d, stderr %q", code, errOut.String())
	}
	if got := out.String(); got != "infer-hub dev\n" {
		t.Fatalf("stdout %q", got)
	}
}

func TestRunUnknownFlag(t *testing.T) {
	var out, errOut bytes.Buffer
	if code := run([]string{"--bogus"}, &out, &errOut); code != 2 {
		t.Fatalf("exit %d", code)
	}
}

func goTool(t *testing.T) string {
	if p, err := exec.LookPath("go"); err == nil {
		return p
	}
	p := filepath.Join(runtime.GOROOT(), "bin", "go")
	if runtime.GOOS == "windows" {
		p += ".exe"
	}
	return p
}

// The build script injects the version with -X main.version; check the built exe prints it.
func TestBuildInjectsVersion(t *testing.T) {
	if testing.Short() {
		t.Skip("builds the binary")
	}
	exe := filepath.Join(t.TempDir(), "infer-hub.exe")
	build := exec.Command(goTool(t), "build", "-trimpath", "-ldflags", "-s -w -H=windowsgui -X main.version=9.8.7-test", "-o", exe, ".")
	if out, err := build.CombinedOutput(); err != nil {
		t.Fatalf("build: %v\n%s", err, out)
	}
	out, err := exec.Command(exe, "--version").Output()
	if err != nil {
		t.Fatal(err)
	}
	if strings.TrimSpace(string(out)) != "infer-hub 9.8.7-test" {
		t.Fatalf("got %q", out)
	}
	testGUIExe(t, exe)
}

func TestParseFlags(t *testing.T) {
	var errOut bytes.Buffer
	o, err := parseFlags(nil, &errOut)
	if err != nil || o.uiPort != -1 || o.configDir != "" || o.noBrowser || o.start != "" || o.version {
		t.Fatalf("%+v %v", o, err)
	}
	o, err = parseFlags([]string{"--ui-port", "0", "--config-dir", `C:\cfg`, "--no-browser", "--start", "p1"}, &errOut)
	if err != nil || o.uiPort != 0 || o.configDir != `C:\cfg` || !o.noBrowser || o.start != "p1" {
		t.Fatalf("%+v %v", o, err)
	}
	for _, bad := range [][]string{{"--ui-port", "70000"}, {"--ui-port", "x"}, {"extra"}, {"--start"}} {
		if _, err := parseFlags(bad, &errOut); err == nil {
			t.Errorf("%v accepted", bad)
		}
	}
	var out bytes.Buffer
	if code := run([]string{"stray"}, &out, &errOut); code != 2 {
		t.Fatalf("exit %d", code)
	}
	if code := run([]string{"-h"}, &out, &errOut); code != 0 || !strings.Contains(errOut.String(), "usage: infer-hub") {
		t.Fatalf("exit %d: %s", code, errOut.String())
	}
}

// syncBuf is a goroutine-safe writer.
type syncBuf struct {
	mu sync.Mutex
	b  bytes.Buffer
}

func (s *syncBuf) Write(p []byte) (int, error) { s.mu.Lock(); defer s.mu.Unlock(); return s.b.Write(p) }
func (s *syncBuf) String() string              { s.mu.Lock(); defer s.mu.Unlock(); return s.b.String() }

func waitOut(t *testing.T, b *syncBuf, sub string) {
	t.Helper()
	deadline := time.Now().Add(10 * time.Second)
	for !strings.Contains(b.String(), sub) {
		if time.Now().After(deadline) {
			t.Fatalf("no %q in output:\n%s", sub, b.String())
		}
		time.Sleep(20 * time.Millisecond)
	}
}

// readySettings writes settings for the fake server and a models dir with one model.
func readySettings(t *testing.T) (dir string, st config.Settings) {
	t.Helper()
	root := t.TempDir()
	models := filepath.Join(root, "models")
	os.MkdirAll(models, 0o755)
	os.WriteFile(filepath.Join(models, "m.ninfer"), []byte("x"), 0o644)
	dir = filepath.Join(root, "cfg")
	store, err := config.Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	st = config.DefaultSettings()
	st.NinferServe, st.ModelsDir = testsrv.Exe(), models
	st.ProxyPort, st.ServerPort = testsrv.FreePort(t), testsrv.FreePort(t)
	if err := store.SaveSettings(st); err != nil {
		t.Fatal(err)
	}
	return dir, st
}

func TestRunAppStartAndShutdown(t *testing.T) {
	dir, st := readySettings(t)
	var out, errOut syncBuf
	ctx, cancel := context.WithCancel(context.Background())
	var opened []string
	var mu sync.Mutex
	h := hooks{serveEnv: testsrv.Env(), openBrowser: func(u string) error {
		mu.Lock()
		opened = append(opened, u)
		mu.Unlock()
		return nil
	}}
	code := make(chan int, 1)
	go func() {
		code <- runApp(ctx, cliOptions{uiPort: 0, configDir: dir, start: "m-default"}, &out, &errOut, h)
	}()
	waitOut(t, &out, "server ready on")
	waitOut(t, &out, "proxy for clients: http://127.0.0.1:"+strconv.Itoa(st.ProxyPort)+"/v1")
	mu.Lock()
	if len(opened) != 1 || !strings.HasPrefix(opened[0], "http://127.0.0.1:") {
		t.Fatalf("browser: %v", opened)
	}
	mu.Unlock()
	if ports.IsFree(st.ServerPort) {
		t.Fatal("server not listening")
	}
	cancel()
	select {
	case c := <-code:
		if c != 0 {
			t.Fatalf("exit %d: %s", c, errOut.String())
		}
	case <-time.After(10 * time.Second):
		t.Fatal("runApp did not return")
	}
	if !ports.IsFree(st.ServerPort) || !ports.IsFree(st.ProxyPort) {
		t.Fatal("server or proxy still listening after shutdown")
	}
	o := out.String()
	for _, s := range []string{"UI: http://127.0.0.1:", "server starting", "server ready", "stopping the server and exiting", "server stopped"} {
		if !strings.Contains(o, s) {
			t.Errorf("missing %q in:\n%s", s, o)
		}
	}
}

func TestRunAppFirstRunAndBadStart(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "cfg")
	var out, errOut syncBuf
	ctx, cancel := context.WithCancel(context.Background())
	code := make(chan int, 1)
	go func() {
		code <- runApp(ctx, cliOptions{uiPort: 0, configDir: dir, noBrowser: true, start: "nope"}, &out, &errOut, hooks{})
	}()
	waitOut(t, &out, "first run: open the UI")
	waitOut(t, &out, `cannot start "nope"`)
	cancel()
	if c := <-code; c != 0 {
		t.Fatalf("exit %d", c)
	}
	if _, err := os.Stat(dir); err != nil {
		t.Fatal("config dir not created")
	}
}

func TestRunAppUIPortBusy(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	var out, errOut syncBuf
	o := cliOptions{uiPort: ln.Addr().(*net.TCPAddr).Port, configDir: t.TempDir(), noBrowser: true}
	if c := runApp(context.Background(), o, &out, &errOut, hooks{}); c != 1 || !strings.Contains(errOut.String(), "cannot listen on UI port") {
		t.Fatalf("exit %d: %s", c, errOut.String())
	}
}

func TestReplaySubcommand(t *testing.T) {
	dir, st := readySettings(t)
	var out, errOut syncBuf
	ctx, cancel := context.WithCancel(context.Background())
	code := make(chan int, 1)
	go func() {
		code <- runApp(ctx, cliOptions{uiPort: 0, configDir: dir, noBrowser: true, start: "m-default"}, &out, &errOut,
			hooks{serveEnv: testsrv.Env("FAKE_CHAT=markup")})
	}()
	defer func() {
		cancel()
		<-code
	}()
	waitOut(t, &out, "server ready on")
	proxyURL := "http://127.0.0.1:" + strconv.Itoa(st.ProxyPort) + "/v1"
	resp, err := http.Post(proxyURL+"/chat/completions", "application/json", strings.NewReader(
		`{"stream":true,"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"shell"}}]}`))
	if err != nil {
		t.Fatal(err)
	}
	io.ReadAll(resp.Body)
	resp.Body.Close()
	waitOut(t, &out, "tool-failure record saved: ")
	m := regexp.MustCompile(`tool-failure record saved: (\S+)`).FindStringSubmatch(out.String())
	id := m[1]
	failDir := filepath.Join(dir, "failures")
	count := func() int { ents, _ := os.ReadDir(failDir); return len(ents) }

	var rout, rerr bytes.Buffer
	if c := run([]string{"replay", id, "--count", "2", "--config-dir", dir}, &rout, &rerr); c != 1 {
		t.Fatalf("exit %d: %s %s", c, rout.String(), rerr.String())
	}
	if s := rout.String(); !strings.Contains(s, "-> "+proxyURL) || !strings.Contains(s, "summary: markup 2/2") {
		t.Fatal(s)
	}
	// by file, options before the record, without strict
	rout.Reset()
	if c := run([]string{"replay", "--no-strict", "--count", "1", "--url", proxyURL, filepath.Join(failDir, id+".json")}, &rout, &rerr); c != 1 ||
		!strings.Contains(rout.String(), "without strict") {
		t.Fatalf("exit %d: %s", c, rout.String())
	}
	time.Sleep(2 * time.Second) // replays would have been saved by now
	if n := count(); n != 1 {
		t.Fatalf("%d records, replays must not be stored", n)
	}

	// exit 0: no markup in the answers
	plain := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(`{"choices":[{"finish_reason":"stop","message":{"content":"","tool_calls":[{"function":{"name":"shell","arguments":"{}"}}]}}]}`))
	}))
	defer plain.Close()
	rout.Reset()
	if c := run([]string{"replay", id, "--config-dir", dir, "--count", "3", "--url", plain.URL + "/v1"}, &rout, &rerr); c != 0 ||
		!strings.Contains(rout.String(), "summary: ok 3/3") {
		t.Fatalf("exit %d: %s", c, rout.String())
	}

	// exit 2: usage and setup errors
	for _, args := range [][]string{{"replay"}, {"replay", id, "other"}, {"replay", id, "--count", "0"},
		{"replay", "2026-01-01T00-00-00-000Z-1", "--config-dir", dir}, {"replay", "--bogus", id}} {
		rerr.Reset()
		if c := run(args, &rout, &rerr); c != 2 || rerr.Len() == 0 {
			t.Errorf("%v: exit %d, stderr %q", args, c, rerr.String())
		}
	}
	if c := run([]string{"replay", "-h"}, &rout, &rerr); c != 0 {
		t.Fatalf("help exit %d", c)
	}
}

func TestOpenUIAtStart(t *testing.T) {
	for _, c := range []struct{ noBrowser, setting, ready, want bool }{
		{false, true, true, true},
		{false, false, true, false},
		{false, false, false, true}, // first run opens anyway
		{true, true, true, false},
		{true, false, false, false},
	} {
		if got := openUIAtStart(c.noBrowser, c.setting, c.ready); got != c.want {
			t.Errorf("%+v: got %v", c, got)
		}
	}
}

// TestRunAppOpenUIOnStartOff: with openUIOnStart false the start opens no browser, but a second
// start still opens the running instance's UI.
func TestRunAppOpenUIOnStartOff(t *testing.T) {
	dir, st := readySettings(t)
	if !st.OpenUIOnStart {
		t.Fatal("openUIOnStart must default to true")
	}
	store, _ := config.Open(dir)
	st.OpenUIOnStart = false
	if err := store.SaveSettings(st); err != nil {
		t.Fatal(err)
	}
	var first recorder
	out, stop := startApp(t, dir, cliOptions{uiPort: 0}, hooks{serveEnv: testsrv.Env(), openBrowser: first.open})
	in, err := readInstance(dir)
	if err != nil || !strings.Contains(out.String(), "UI: ") {
		t.Fatal(err)
	}
	var second recorder
	if c := runApp(context.Background(), cliOptions{uiPort: 0, configDir: dir}, &syncBuf{}, &syncBuf{}, hooks{openBrowser: second.open}); c != 0 ||
		len(second.get()) != 1 || second.get()[0] != in.URL {
		t.Fatalf("second start: exit %d, opened %v", c, second.get())
	}
	if got := first.get(); len(got) != 0 { // checked late: the start opens it after "UI:"
		t.Fatalf("browser opened at start: %v", got)
	}
	if c := stop(); c != 0 {
		t.Fatalf("exit %d", c)
	}
}

func TestAutostartCommand(t *testing.T) {
	exe, _ := os.Executable()
	def, _ := config.ResolveDir("")
	if got := autostartCommand(def); got != `"`+exe+`"` {
		t.Fatalf("default dir: %s", got)
	}
	if got := autostartCommand(`D:\cfg`); got != `"`+exe+`" --config-dir "D:\cfg"` {
		t.Fatalf("other dir: %s", got)
	}
}
