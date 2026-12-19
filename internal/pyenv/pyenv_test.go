package pyenv

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"

	"infer-hub/internal/config"
	"infer-hub/internal/pyenv/fakepy"
)

func TestMain(m *testing.M) {
	fakepy.MaybeRun()
	os.Exit(m.Run())
}

func TestParsePyList(t *testing.T) {
	for _, c := range []struct {
		out, path string
		minor     int
		ok        bool
	}{
		{" -V:3.13 *        C:\\Users\\x\\Python313\\python.exe\r\n", `C:\Users\x\Python313\python.exe`, 13, true},
		{" -V:3.12 *        C:\\P\\Python312\\python.exe\n -V:3.13          C:\\Program Files\\Python313\\python.exe\n", `C:\Program Files\Python313\python.exe`, 13, true},
		{" -3.11-64        C:\\Old\\python.exe\n -3.11-64 *      C:\\Def\\python.exe\n", `C:\Def\python.exe`, 11, true},
		{" -V:3.9 *         C:\\P39\\python.exe\n", "", -1, false},
		{" -V:3.13 *        C:\\a\\python.exe\n -V:2.7  C:\\p27\\python.exe\n -V:Astral/CPython3.14 C:\\u\\python.exe\n", `C:\a\python.exe`, 13, true},
		{"No installed Pythons found!\n", "", -1, false},
	} {
		path, minor, ok := ParsePyList(c.out, MinMinor, 0)
		if path != c.path || minor != c.minor || ok != c.ok {
			t.Errorf("%q: %q %d %v", c.out, path, minor, ok)
		}
	}
}

func TestParseVersion(t *testing.T) {
	for _, c := range []struct {
		out, v string
		ok     bool
	}{{"Python 3.13.14\r\n", "3.13.14", true}, {"Python 3.10.0", "3.10.0", true}, {"Python 3.9.19", "3.9.19", false},
		{"Python was not found; run without arguments to install from the Microsoft Store", "", false}, {"", "", false}} {
		if v, ok := ParseVersion(c.out, MinMinor, 0); v != c.v || ok != c.ok {
			t.Errorf("%q: %q %v", c.out, v, ok)
		}
	}
}

type fx struct {
	dir, py, python string
	pipLog          string
}

// newFx installs a fake py.exe and python.exe; kv are FAKE_* settings.
func newFx(t *testing.T) *fx {
	t.Helper()
	dir := t.TempDir()
	f := &fx{dir: dir, pipLog: filepath.Join(dir, "pip.log")}
	var err error
	if f.py, err = fakepy.Install(filepath.Join(dir, "launcher", "py.exe")); err != nil {
		t.Fatal(err)
	}
	if f.python, err = fakepy.Install(filepath.Join(dir, "Python 313", "python.exe")); err != nil {
		t.Fatal(err)
	}
	return f
}

func (f *fx) env(kv ...string) []string {
	return fakepy.Env(append([]string{"FAKE_PY_SELF=" + f.python, "FAKE_PIP_LOG=" + f.pipLog}, kv...)...)
}

func TestFinder(t *testing.T) {
	f := newFx(t)
	ctx := context.Background()
	missing := filepath.Join(f.dir, "missing.exe")
	b, err := Finder{Env: f.env(), PyLaunch: f.py, Python: missing}.Find(ctx)
	if err != nil || b.Path != f.python || b.Version != "3.13.1" || b.From != "py" {
		t.Fatalf("py: %+v %v", b, err)
	}
	// no py launcher: python.exe on PATH
	b, err = Finder{Env: f.env(), PyLaunch: missing, Python: f.python}.Find(ctx)
	if err != nil || b.From != "PATH" || b.Path != f.python {
		t.Fatalf("PATH: %+v %v", b, err)
	}
	// the launcher lists nothing usable: python.exe
	b, err = Finder{Env: f.env("FAKE_PY_LIST=none"), PyLaunch: f.py, Python: f.python}.Find(ctx)
	if err != nil || b.From != "PATH" {
		t.Fatalf("none listed: %+v %v", b, err)
	}
	// too old everywhere, or nothing at all
	if _, err := (Finder{Env: f.env("FAKE_PY_VERSION=3.9.7"), PyLaunch: f.py, Python: f.python}).Find(ctx); !errors.Is(err, ErrNoPython) {
		t.Fatalf("too old: %v", err)
	}
	if _, err := (Finder{Env: f.env(), PyLaunch: missing, Python: missing}).Find(ctx); !errors.Is(err, ErrNoPython) {
		t.Fatalf("missing: %v", err)
	}
	// Stage 37.3: a minimum from requires-python
	if _, err := (Finder{Env: f.env("FAKE_PY_VERSION=3.11.9", `FAKE_PY_LIST= -V:3.11 *  `+f.python), PyLaunch: f.py, Python: f.python, MinMinor: 12}).Find(ctx); !errors.Is(err, ErrNoPython) ||
		err.Error() != "Basalt needs Python 3.12 or newer to make its environment; install it from python.org or set basaltPython in Settings" {
		t.Fatalf("3.11 with minimum 3.12: %v", err)
	}
	b, err = Finder{Env: f.env(), PyLaunch: f.py, Python: missing, MinMinor: 12}.Find(ctx)
	if err != nil || b.Version != "3.13.1" || b.From != "py" {
		t.Fatalf("3.13 with minimum 3.12: %+v %v", b, err)
	}
	if _, err := (Finder{Env: f.env(), PyLaunch: missing, Python: missing}).Find(ctx); err == nil || !strings.Contains(err.Error(), "Python 3.10 or newer") {
		t.Fatalf("default minimum text: %v", err)
	}
}

// Stage 37 review: requires-python is checked on the full version; a candidate it excludes (patch
// bound, !=) gives way to the next one of the launcher, then python.exe.
func TestFinderRequiresPython(t *testing.T) {
	f := newFx(t)
	ctx := context.Background()
	missing := filepath.Join(f.dir, "missing.exe")
	p314, _ := fakepy.Install(filepath.Join(f.dir, "P314", "python.exe"))
	p312, _ := fakepy.Install(filepath.Join(f.dir, "P312", "python.exe"))
	os.WriteFile(filepath.Join(f.dir, "P314", "version.txt"), []byte("3.14.2"), 0o644)
	os.WriteFile(filepath.Join(f.dir, "P312", "version.txt"), []byte("3.12.1"), 0o644)
	list := `FAKE_PY_LIST= -V:3.14 *  ` + p314 + `\n -V:3.12    ` + p312
	// != 3.14.*: the 3.14 default gives way to 3.12
	b, err := Finder{Env: f.env(list), PyLaunch: f.py, Python: missing, MinMinor: 12, RequiresPython: ">=3.12,!=3.14.*"}.Find(ctx)
	if err != nil || b.Path != p312 || b.Version != "3.12.1" {
		t.Fatalf("!=: %+v %v", b, err)
	}
	// a patch bound 3.12.1 does not meet; with 3.14 excluded too nothing is left
	_, err = Finder{Env: f.env(list), PyLaunch: f.py, Python: missing, MinMinor: 12, RequiresPython: ">=3.12.4,<3.14"}.Find(ctx)
	if !errors.Is(err, ErrNoPython) || !strings.Contains(err.Error(), `(requires-python ">=3.12.4,<3.14")`) {
		t.Fatalf("patch bound: %v", err)
	}
	// ... python.exe on PATH (3.13.1) is the fallback
	b, err = Finder{Env: f.env(list), PyLaunch: f.py, Python: f.python, MinMinor: 12, RequiresPython: ">=3.12.4,<3.14"}.Find(ctx)
	if err != nil || b.From != "PATH" || b.Version != "3.13.1" {
		t.Fatalf("PATH fallback: %+v %v", b, err)
	}
}

func TestParsePyCandidates(t *testing.T) {
	out := " -V:3.12          C:\\A\\python.exe\n -V:3.14          C:\\B\\python.exe\n -V:3.12 *        C:\\C\\python.exe\n -V:3.9  C:\\D\\python.exe\n"
	c := ParsePyCandidates(out, 10, 0)
	var got []string
	for _, x := range c {
		got = append(got, x.Path)
	}
	if strings.Join(got, ",") != `C:\B\python.exe,C:\C\python.exe,C:\A\python.exe` {
		t.Fatalf("%v", got)
	}
}

// Stage 37.3: the minimum on recorded launcher outputs.
func TestParsePyListMinimum(t *testing.T) {
	out := " -V:3.13 *        C:\\P313\\python.exe\n -V:3.11          C:\\P311\\python.exe\n"
	if p, n, ok := ParsePyList(out, 12, 0); !ok || n != 13 || p != `C:\P313\python.exe` {
		t.Errorf("%q %d %v", p, n, ok)
	}
	if _, _, ok := ParsePyList(" -V:3.11 *  C:\\P311\\python.exe\n", 12, 0); ok {
		t.Error("3.11 accepted with minimum 12")
	}
	if _, ok := ParseVersion("Python 3.11.9", 12, 0); ok {
		t.Error("3.11.9 accepted with minimum 12")
	}
	if v, ok := ParseVersion("Python 3.12.0", 12, 0); !ok || v != "3.12.0" {
		t.Errorf("%q %v", v, ok)
	}
	// an upper bound (exclusive): the newest allowed one, not the newest installed
	out = " -V:3.14 *        C:\\P314\\python.exe\n -V:3.13          C:\\P313\\python.exe\n -V:3.11          C:\\P311\\python.exe\n"
	if p, n, ok := ParsePyList(out, 12, 14); !ok || n != 13 || p != `C:\P313\python.exe` {
		t.Errorf("upper bound: %q %d %v", p, n, ok)
	}
	if _, _, ok := ParsePyList(out, 12, 13); ok {
		t.Error("3.12 only accepted something")
	}
	if _, ok := ParseVersion("Python 3.14.0", 12, 14); ok {
		t.Error("3.14.0 accepted below 3.14")
	}
	for _, c := range []struct {
		e    NoPythonError
		want string
	}{{NoPythonError{Minor: 12}, "Python 3.12 or newer"}, {NoPythonError{Minor: 12, MaxMinor: 14}, "Python 3.12 to 3.13"},
		{NoPythonError{Minor: 12, MaxMinor: 13}, "needs Python 3.12 to make"}} {
		if !strings.Contains(c.e.Error(), c.want) {
			t.Errorf("%+v: %q", c.e, c.e.Error())
		}
	}
}

func (f *fx) maker(kv ...string) (*Maker, Request) {
	env := f.env(kv...)
	req := filepath.Join(f.dir, "requirements.txt")
	os.WriteFile(req, []byte("jinja2==3.1.6\n"), 0o644)
	sha, _ := config.RequirementsSHA256(req)
	return &Maker{Finder: Finder{Env: env, PyLaunch: f.py, Python: filepath.Join(f.dir, "missing.exe")}, Env: env},
		Request{Dir: filepath.Join(f.dir, "cfg", "basalt-venv", config.VenvHash(sha)), Requirements: req, SHA256: sha}
}

func (f *fx) pipRuns() int {
	b, _ := os.ReadFile(f.pipLog)
	return strings.Count(string(b), "\n")
}

type lines struct {
	mu sync.Mutex
	l  []string
}

func (l *lines) add(s string) { l.mu.Lock(); l.l = append(l.l, s); l.mu.Unlock() }
func (l *lines) has(sub string) bool {
	l.mu.Lock()
	defer l.mu.Unlock()
	for _, x := range l.l {
		if strings.Contains(x, sub) {
			return true
		}
	}
	return false
}

func noTmp(t *testing.T, r Request) {
	t.Helper()
	if _, err := os.Stat(r.Dir + config.VenvTmpSuffix); !os.IsNotExist(err) {
		t.Fatalf(".tmp left: %v", err)
	}
}

func TestMakeSuccessAndLeftoverTmp(t *testing.T) {
	f := newFx(t)
	m, r := f.maker()
	os.MkdirAll(r.Dir+config.VenvTmpSuffix, 0o755)
	os.WriteFile(filepath.Join(r.Dir+config.VenvTmpSuffix, "junk"), []byte("x"), 0o644)
	var l lines
	if err := m.Make(context.Background(), r, l.add); err != nil {
		t.Fatal(err)
	}
	if !config.VenvReady(r.Dir, r.SHA256) || !l.has("Successfully installed") || !l.has("Python 3.13.1 from py") {
		t.Fatalf("ready %v, lines %v", config.VenvReady(r.Dir, r.SHA256), l.l)
	}
	mk, _ := config.ReadVenvMarker(r.Dir)
	if mk.Python != f.python || mk.PythonVersion != "3.13.1" || mk.RequirementsSHA256 != r.SHA256 {
		t.Fatalf("marker %+v", mk)
	}
	noTmp(t, r)
	b, _ := os.ReadFile(f.pipLog)
	if !strings.Contains(string(b), "-m pip install --disable-pip-version-check --no-input -r "+r.Requirements) {
		t.Fatalf("pip args %q", b)
	}
	// ready: no second run
	if err := m.Make(context.Background(), r, nil); err != nil || f.pipRuns() != 1 {
		t.Fatalf("%v, pip runs %d", err, f.pipRuns())
	}
	envs := List(filepath.Dir(r.Dir))
	if len(envs) != 1 || !envs[0].Ready || envs[0].Hash != config.VenvHash(r.SHA256) || envs[0].Bytes == 0 {
		t.Fatalf("list %+v", envs)
	}
}

func TestMakePipFailure(t *testing.T) {
	f := newFx(t)
	m, r := f.maker("FAKE_PIP_EXIT=1")
	err := m.Make(context.Background(), r, nil)
	if err == nil || !strings.Contains(err.Error(), "ERROR: No matching distribution found for jinja2==3.1.6") {
		t.Fatalf("err %v", err)
	}
	if _, err := os.Stat(r.Dir); !os.IsNotExist(err) {
		t.Fatal("environment made")
	}
	noTmp(t, r)
}

func TestMakeNoPython(t *testing.T) {
	f := newFx(t)
	m, r := f.maker("FAKE_PY_VERSION=3.8.10")
	if err := m.Make(context.Background(), r, nil); !errors.Is(err, ErrNoPython) {
		t.Fatalf("err %v", err)
	}
	noTmp(t, r)
}

func TestMakeCancelMidPip(t *testing.T) {
	f := newFx(t)
	m, r := f.maker("FAKE_PIP_SLEEP_MS=20000")
	ctx, cancel := context.WithCancel(context.Background())
	var l lines
	errc := make(chan error, 1)
	go func() { errc <- m.Make(ctx, r, l.add) }()
	deadline := time.Now().Add(15 * time.Second)
	for !l.has("Downloading") {
		if time.Now().After(deadline) {
			t.Fatal("pip did not start")
		}
		time.Sleep(20 * time.Millisecond)
	}
	t0 := time.Now()
	cancel()
	select {
	case err := <-errc:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("err %v", err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("cancel did not stop pip")
	}
	if d := time.Since(t0); d > 5*time.Second {
		t.Fatalf("cancel took %s", d)
	}
	noTmp(t, r)
}

func TestMakePipTimeout(t *testing.T) {
	f := newFx(t)
	m, r := f.maker("FAKE_PIP_SLEEP_MS=20000")
	m.PipTimeout = 500 * time.Millisecond
	if err := m.Make(context.Background(), r, nil); err == nil || !strings.Contains(err.Error(), "no result after 500ms") {
		t.Fatalf("err %v", err)
	}
	noTmp(t, r)
}

func TestMakeTwoCallers(t *testing.T) {
	f := newFx(t)
	m, r := f.maker("FAKE_PIP_SLEEP_MS=1500")
	var l1, l2 lines
	var wg sync.WaitGroup
	errs := make([]error, 2)
	wg.Add(1)
	go func() { defer wg.Done(); errs[0] = m.Make(context.Background(), r, l1.add) }()
	deadline := time.Now().Add(15 * time.Second)
	for !l1.has("Downloading") {
		if time.Now().After(deadline) {
			t.Fatal("pip did not start")
		}
		time.Sleep(20 * time.Millisecond)
	}
	wg.Add(1)
	go func() { defer wg.Done(); errs[1] = m.Make(context.Background(), r, l2.add) }()
	wg.Wait()
	if errs[0] != nil || errs[1] != nil || f.pipRuns() != 1 || !l2.has("Successfully installed") {
		t.Fatalf("errs %v, pip runs %d, second caller lines %v", errs, f.pipRuns(), l2.l)
	}
}

// holdOnInstalled returns a Make log func that opens a file in the .tmp folder when pip is done
// (before the rename), like a virus scanner, and the channel that gets the open file.
func holdOnInstalled(t *testing.T, r Request) (func(string), chan *os.File) {
	held := make(chan *os.File, 1)
	return func(l string) {
		if !strings.Contains(l, "Successfully installed") {
			return
		}
		h, err := os.Open(config.VenvPython(r.Dir + config.VenvTmpSuffix))
		if err != nil {
			t.Error(err)
		}
		t.Cleanup(func() { h.Close() })
		held <- h
	}, held
}

func TestMakeRetriesLockedRename(t *testing.T) {
	if runtime.GOOS != "windows" {
		t.Skip("open files block a rename only on Windows")
	}
	f := newFx(t)
	m, r := f.maker()
	m.RenameTimeout = 20 * time.Second
	log, held := holdOnInstalled(t, r)
	var freed time.Time
	done := make(chan struct{})
	go func() {
		defer close(done)
		h := <-held
		time.Sleep(700 * time.Millisecond)
		freed = time.Now()
		h.Close()
	}()
	err := m.Make(context.Background(), r, log)
	end := time.Now()
	<-done
	if err != nil || !config.VenvReady(r.Dir, r.SHA256) {
		t.Fatalf("err %v", err)
	}
	if end.Before(freed) {
		t.Fatal("the open file did not block the rename: nothing tested")
	}
	noTmp(t, r)
}

func TestMakeLockedRenameGivesUpOrCancels(t *testing.T) {
	if runtime.GOOS != "windows" {
		t.Skip("open files block a rename only on Windows")
	}
	f := newFx(t)
	m, r := f.maker()
	m.RenameTimeout = 300 * time.Millisecond
	log, held := holdOnInstalled(t, r)
	if err := m.Make(context.Background(), r, log); err == nil || !strings.Contains(err.Error(), "cannot rename "+r.Dir+config.VenvTmpSuffix) {
		t.Fatalf("err %v", err)
	}
	(<-held).Close()

	m.RenameTimeout = time.Minute
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	log, held = holdOnInstalled(t, r)
	errc := make(chan error, 1)
	go func() { errc <- m.Make(ctx, r, log) }()
	select {
	case <-held:
	case err := <-errc:
		t.Fatalf("ended before pip was done: %v", err)
	}
	time.Sleep(300 * time.Millisecond) // into the retries
	cancel()
	select {
	case err := <-errc:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("err %v", err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("cancel did not stop the retries")
	}
}

func TestRenameOtherErrorsAtOnce(t *testing.T) {
	d := t.TempDir()
	t0 := time.Now()
	if err := rename(context.Background(), filepath.Join(d, "missing"), filepath.Join(d, "x"), time.Minute); !os.IsNotExist(err) || time.Since(t0) > 5*time.Second {
		t.Fatalf("%v after %s", err, time.Since(t0))
	}
}

// The UI lists the environments while one is made; the listing's open handles must not make
// the rename or the removal of .tmp fail (RenameTimeout 1 ns: no retry hides it).
func TestMakeWhileListed(t *testing.T) {
	f := newFx(t)
	m, r := f.maker()
	m.RenameTimeout = 1
	stop, done := make(chan struct{}), make(chan struct{})
	go func() {
		defer close(done)
		for {
			select {
			case <-stop:
				return
			default:
				List(filepath.Dir(r.Dir))
			}
		}
	}()
	defer func() { close(stop); <-done }()
	for i := 0; i < 10; i++ {
		if err := m.Make(context.Background(), r, nil); err != nil {
			t.Fatalf("run %d: %v", i, err)
		}
		if err := RemoveAll(r.Dir); err != nil {
			t.Fatal(err)
		}
	}
}

// Stage 37.5: pip-pyproject and uv.

// installTree makes a fake Basalt top with pyproject.toml and uv.lock; snapshot lists its files.
func installTree(t *testing.T) string {
	t.Helper()
	top := filepath.Join(t.TempDir(), "basalt")
	os.MkdirAll(filepath.Join(top, "bin"), 0o755)
	os.WriteFile(filepath.Join(top, "bin", "basalt.exe"), []byte("exe"), 0o644)
	os.WriteFile(filepath.Join(top, "pyproject.toml"), []byte("[project]\ndependencies = [\"numpy==2.5.3\"]\n"), 0o644)
	os.WriteFile(filepath.Join(top, "uv.lock"), []byte("version = 1\n"), 0o644)
	return top
}

func snapshot(t *testing.T, dir string) map[string]string {
	t.Helper()
	m := map[string]string{}
	filepath.WalkDir(dir, func(p string, d os.DirEntry, err error) error {
		if err == nil && !d.IsDir() {
			b, _ := os.ReadFile(p)
			rel, _ := filepath.Rel(dir, p)
			m[rel] = string(b)
		}
		return nil
	})
	return m
}

func sameTree(t *testing.T, top string, before map[string]string) {
	t.Helper()
	after := snapshot(t, top)
	if len(after) != len(before) {
		t.Fatalf("install changed: %v", after)
	}
	for k, v := range before {
		if after[k] != v {
			t.Fatalf("install file %s changed", k)
		}
	}
	if _, err := os.Stat(filepath.Join(top, ".venv")); !os.IsNotExist(err) {
		t.Fatal(".venv made in the install")
	}
}

func (f *fx) uvMaker(t *testing.T, kv ...string) (*Maker, Request, string, string) {
	t.Helper()
	top := installTree(t)
	uv, err := fakepy.Install(filepath.Join(f.dir, "uv", "uv.exe"))
	if err != nil {
		t.Fatal(err)
	}
	uvLog := filepath.Join(f.dir, "uv.log")
	env := f.env(append([]string{"FAKE_UV_LOG=" + uvLog}, kv...)...)
	lock := filepath.Join(top, "uv.lock")
	sha, _ := config.UVLockSHA256(lock)
	return &Maker{Finder: Finder{Env: env, PyLaunch: f.py, Python: filepath.Join(f.dir, "missing.exe")}, Env: env},
		Request{Dir: filepath.Join(f.dir, "cfg", "basalt-venv", config.VenvHash(sha)), Requirements: lock, SHA256: sha,
			Method: config.PyMethodUV, MinMinor: 12, UV: uv}, top, uvLog
}

func uvCalls(t *testing.T, log string) []fakepy.UVCall {
	t.Helper()
	b, _ := os.ReadFile(log)
	var out []fakepy.UVCall
	for _, l := range strings.Split(strings.TrimSpace(string(b)), "\n") {
		if l == "" {
			continue
		}
		var c fakepy.UVCall
		if err := json.Unmarshal([]byte(l), &c); err != nil {
			t.Fatal(err)
		}
		out = append(out, c)
	}
	return out
}

func TestMakePipPyproject(t *testing.T) {
	f := newFx(t)
	top := installTree(t)
	before := snapshot(t, top)
	env := f.env()
	pp := config.Pyproject{Dependencies: []string{"numpy==2.5.3", "jinja2==3.1.6"}, RequiresPython: ">=3.12"}
	sha := config.PyprojectSHA256(pp)
	m := &Maker{Finder: Finder{Env: env, PyLaunch: f.py, Python: filepath.Join(f.dir, "missing.exe")}, Env: env}
	r := Request{Dir: filepath.Join(f.dir, "cfg", "basalt-venv", config.VenvHash(sha)), Requirements: filepath.Join(top, "pyproject.toml"),
		SHA256: sha, Method: config.PyMethodPipPyproject, MinMinor: 12, Dependencies: pp.Dependencies}
	var l lines
	if err := m.Make(context.Background(), r, l.add); err != nil {
		t.Fatal(err)
	}
	mk, _ := config.ReadVenvMarker(r.Dir)
	if !config.VenvReady(r.Dir, sha) || mk.Method != config.PyMethodPipPyproject || !l.has("pip, pyproject.toml") {
		t.Fatalf("marker %+v, lines %v", mk, l.l)
	}
	b, _ := os.ReadFile(filepath.Join(r.Dir, PyprojectRequirements))
	if string(b) != "numpy==2.5.3\njinja2==3.1.6\n" {
		t.Fatalf("requirements file %q", b)
	}
	pl, _ := os.ReadFile(f.pipLog)
	if !strings.Contains(string(pl), "-r "+filepath.Join(r.Dir+config.VenvTmpSuffix, PyprojectRequirements)) {
		t.Fatalf("pip args %q", pl)
	}
	noTmp(t, r)
	sameTree(t, top, before)
}

func TestMakeUV(t *testing.T) {
	f := newFx(t)
	m, r, top, uvLog := f.uvMaker(t)
	before := snapshot(t, top)
	var l lines
	if err := m.Make(context.Background(), r, l.add); err != nil {
		t.Fatal(err)
	}
	mk, _ := config.ReadVenvMarker(r.Dir)
	if !config.VenvReady(r.Dir, r.SHA256) || mk.Method != config.PyMethodUV || mk.PythonVersion != "3.13.1" ||
		!l.has("uv, uv.lock") || !l.has("Installed 10 packages") {
		t.Fatalf("marker %+v, lines %v", mk, l.l)
	}
	calls := uvCalls(t, uvLog)
	want := []string{"sync", "--frozen", "--no-dev", "--no-install-project", "--no-python-downloads", "--python", f.python}
	if len(calls) != 1 || strings.Join(calls[0].Args, " ") != strings.Join(want, " ") ||
		!strings.EqualFold(filepath.Clean(calls[0].Cwd), filepath.Clean(top)) || calls[0].Env != r.Dir+config.VenvTmpSuffix {
		t.Fatalf("uv calls %+v", calls)
	}
	if f.pipRuns() != 0 {
		t.Fatal("pip ran for uv")
	}
	noTmp(t, r)
	sameTree(t, top, before)
	// ready: no second run
	if err := m.Make(context.Background(), r, nil); err != nil || len(uvCalls(t, uvLog)) != 1 {
		t.Fatalf("%v, uv runs %d", err, len(uvCalls(t, uvLog)))
	}
}

func TestMakeUVFailure(t *testing.T) {
	f := newFx(t)
	m, r, top, _ := f.uvMaker(t, "FAKE_UV_EXIT=2")
	before := snapshot(t, top)
	err := m.Make(context.Background(), r, nil)
	if err == nil || err.Error() != "uv sync failed: error: Failed to download `psutil==7.2.2`" {
		t.Fatalf("err %v", err)
	}
	if _, err := os.Stat(r.Dir); !os.IsNotExist(err) {
		t.Fatal("environment made")
	}
	noTmp(t, r)
	sameTree(t, top, before)
}

func TestMakeUVCancelAndTimeout(t *testing.T) {
	f := newFx(t)
	m, r, top, _ := f.uvMaker(t, "FAKE_UV_SLEEP_MS=20000")
	before := snapshot(t, top)
	ctx, cancel := context.WithCancel(context.Background())
	var l lines
	errc := make(chan error, 1)
	go func() { errc <- m.Make(ctx, r, l.add) }()
	deadline := time.Now().Add(15 * time.Second)
	for !l.has("Downloading numpy") {
		if time.Now().After(deadline) {
			t.Fatal("uv did not start")
		}
		time.Sleep(20 * time.Millisecond)
	}
	t0 := time.Now()
	cancel()
	select {
	case err := <-errc:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("err %v", err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("cancel did not stop uv")
	}
	if d := time.Since(t0); d > 5*time.Second {
		t.Fatalf("cancel took %s", d)
	}
	noTmp(t, r)

	m.PipTimeout = 500 * time.Millisecond
	if err := m.Make(context.Background(), r, nil); err == nil || !strings.Contains(err.Error(), "uv sync failed: no result after 500ms") {
		t.Fatalf("timeout err %v", err)
	}
	noTmp(t, r)
	sameTree(t, top, before)
}

func TestMakeMinimumFromRequest(t *testing.T) {
	f := newFx(t)
	m, r, _, uvLog := f.uvMaker(t)
	r.MinMinor = 14
	if err := m.Make(context.Background(), r, nil); !errors.Is(err, ErrNoPython) || !strings.Contains(err.Error(), "Python 3.14 or newer") {
		t.Fatalf("err %v", err)
	}
	if len(uvCalls(t, uvLog)) != 0 {
		t.Fatal("uv ran")
	}
	noTmp(t, r)
}

func TestRequestFor(t *testing.T) {
	py := config.BasaltPy{EnvDir: `C:\e`, Requirements: `C:\b\uv.lock`, SHA256: "ab", Method: config.PyMethodUV, MinMinor: 12,
		Dependencies: []string{"a"}, UV: `C:\uv.exe`}
	r := RequestFor(py)
	if r.Dir != py.EnvDir || r.Requirements != py.Requirements || r.SHA256 != "ab" || r.Method != config.PyMethodUV ||
		r.MinMinor != 12 || len(r.Dependencies) != 1 || r.UV != py.UV {
		t.Fatalf("%+v", r)
	}
}

// Stage 37 review: a uv environment to make with no uv.exe fails with a clear text, nothing left.
func TestMakeUVWithoutUV(t *testing.T) {
	f := newFx(t)
	dir := filepath.Join(t.TempDir(), "basalt-venv", "0123456789ab")
	m := &Maker{Finder: Finder{Env: f.env(), PyLaunch: f.py}, Env: f.env()}
	err := m.Make(context.Background(), Request{Dir: dir, Requirements: filepath.Join(f.dir, "uv.lock"), SHA256: "ab", Method: config.PyMethodUV}, nil)
	if err == nil || !strings.Contains(err.Error(), "uv.exe is not on PATH") {
		t.Fatalf("%v", err)
	}
	if _, err := os.Stat(dir + config.VenvTmpSuffix); !os.IsNotExist(err) {
		t.Fatal(".tmp left")
	}
}

func TestRequestForRequiresPython(t *testing.T) {
	r := RequestFor(config.BasaltPy{RequiresPython: ">=3.12.4", MinMinor: 12, Method: config.PyMethodUV, UV: "uv.exe"})
	if r.RequiresPython != ">=3.12.4" || r.MinMinor != 12 || r.UV != "uv.exe" {
		t.Fatalf("%+v", r)
	}
}
