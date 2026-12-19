// Package pyenv finds a base Python and makes Basalt's Python environments (§3.5): venv and pip
// install of the install's requirements.txt or pyproject.toml dependencies, or uv sync of its
// uv.lock; then marker, rename.
package pyenv

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"infer-hub/internal/config"
	"infer-hub/internal/winproc"
)

// MinMinor is the lowest Python 3 minor version when the install names none (requirements.txt).
const MinMinor = config.DefaultMinPythonMinor

// DefaultPipTimeout is pip's (and uv's) own limit.
const DefaultPipTimeout = 10 * time.Minute

// DefaultRenameTimeout is how long the finished folder's rename is retried while another
// process (e.g. a virus scanner) holds a file in it.
const DefaultRenameTimeout = 5 * time.Second

// diskMu keeps List out of a folder that is being renamed or removed: on Windows an open handle
// inside it makes both fail.
var diskMu sync.RWMutex

// RemoveAll removes an environment folder while no List reads it.
func RemoveAll(dir string) error {
	diskMu.Lock()
	defer diskMu.Unlock()
	return os.RemoveAll(dir)
}

// rename moves a folder; "access denied" and "sharing violation" are retried until limit.
func rename(ctx context.Context, from, to string, limit time.Duration) error {
	const accessDenied, sharingViolation = syscall.Errno(5), syscall.Errno(32)
	for deadline := time.Now().Add(limit); ; {
		diskMu.Lock()
		err := os.Rename(from, to)
		diskMu.Unlock()
		if err == nil || !(errors.Is(err, accessDenied) || errors.Is(err, sharingViolation)) || !time.Now().Before(deadline) {
			return err
		}
		select {
		case <-ctx.Done():
			return context.Cause(ctx)
		case <-time.After(100 * time.Millisecond):
		}
	}
}

// ErrNoPython matches (errors.Is) the start failure when no base interpreter is found.
var ErrNoPython = errors.New("no base Python")

// NoPythonError is that failure; its text names the allowed versions (MaxMinor exclusive, 0 = none)
// and pyproject.toml's requires-python when there is one.
type NoPythonError struct {
	Minor, MaxMinor int
	RequiresPython  string
}

func (e NoPythonError) Error() string {
	want := fmt.Sprintf("Python 3.%d or newer", e.Minor)
	if e.MaxMinor-1 == e.Minor {
		want = fmt.Sprintf("Python 3.%d", e.Minor)
	} else if e.MaxMinor > e.Minor {
		want = fmt.Sprintf("Python 3.%d to 3.%d", e.Minor, e.MaxMinor-1)
	}
	if e.RequiresPython != "" {
		want += fmt.Sprintf(" (requires-python %q)", e.RequiresPython)
	}
	return fmt.Sprintf("Basalt needs %s to make its environment; install it from python.org or set basaltPython in Settings", want)
}

// inRange tells whether 3.n is within [minMinor, maxMinor) (maxMinor 0 = no upper limit).
func inRange(n, minMinor, maxMinor int) bool {
	return n >= minMinor && (maxMinor <= 0 || n < maxMinor)
}

func (e NoPythonError) Is(target error) bool { return target == ErrNoPython }

// Base is the interpreter an environment is made from.
type Base struct {
	Path    string `json:"path"`
	Version string `json:"version"` // "3.13.14"
	From    string `json:"from"`    // "py" (the launcher) or "PATH"
}

// py -0p lines: " -V:3.13 *        C:\…\python.exe" (new launcher), " -3.13-64 *  C:\…" (old).
var pyListRE = regexp.MustCompile(`^\s*-(?:V:)?3\.(\d+)(?:-(?:32|64|arm64))?\s+(\*\s+)?(\S.*?)\s*$`)

// ParsePyList picks the newest 3.x (minMinor <= x < maxMinor, maxMinor 0 = no limit) from
// `py -0p` output; the default (*) wins between equal versions.
func ParsePyList(out string, minMinor, maxMinor int) (path string, minor int, ok bool) {
	c := ParsePyCandidates(out, minMinor, maxMinor)
	if len(c) == 0 {
		return "", -1, false
	}
	return c[0].Path, c[0].Minor, true
}

// PyCandidate is one interpreter of `py -0p`.
type PyCandidate struct {
	Path  string
	Minor int
}

// ParsePyCandidates is every 3.x (minMinor <= x < maxMinor, maxMinor 0 = no limit) of `py -0p`
// output, newest first; the default (*) first between equal versions, else the listed order.
func ParsePyCandidates(out string, minMinor, maxMinor int) []PyCandidate {
	type cand struct {
		PyCandidate
		def bool
	}
	var cs []cand
	for _, l := range strings.Split(out, "\n") {
		m := pyListRE.FindStringSubmatch(strings.TrimRight(l, "\r"))
		if m == nil {
			continue
		}
		n, _ := strconv.Atoi(m[1])
		if !inRange(n, minMinor, maxMinor) {
			continue
		}
		cs = append(cs, cand{PyCandidate{Path: m[3], Minor: n}, m[2] != ""})
	}
	slices.SortStableFunc(cs, func(a, b cand) int {
		if a.Minor != b.Minor {
			return b.Minor - a.Minor
		}
		if a.def != b.def {
			if a.def {
				return -1
			}
			return 1
		}
		return 0
	})
	out2 := make([]PyCandidate, len(cs))
	for i, c := range cs {
		out2[i] = c.PyCandidate
	}
	return out2
}

var versionRE = regexp.MustCompile(`^Python (3)\.(\d+)(\.\d+)?\S*`)

// ParseVersion reads `python --version` ("Python 3.13.14"): the version and whether its minor is
// within [minMinor, maxMinor) (maxMinor 0 = no limit).
func ParseVersion(out string, minMinor, maxMinor int) (version string, ok bool) {
	m := versionRE.FindStringSubmatch(strings.TrimSpace(out))
	if m == nil {
		return "", false
	}
	n, _ := strconv.Atoi(m[2])
	return strings.TrimPrefix(m[0], "Python "), inRange(n, minMinor, maxMinor)
}

// Finder looks for the base interpreter.
type Finder struct {
	Env      []string // nil = inherit
	PyLaunch string   // "" = "py" from PATH
	Python   string   // "" = "python.exe" from PATH
	MinMinor int      // lowest 3.x accepted; 0 = MinMinor
	MaxMinor int      // first 3.x no longer accepted; 0 = no limit
	// RequiresPython is pyproject.toml's requires-python: the full version must satisfy it
	// (config.PythonAllows), also patch bounds and != clauses the minor range cannot express.
	RequiresPython string
}

// allows tells whether `python --version` output is a version f accepts.
func (f Finder) allows(out string, minMinor int) (string, bool) {
	ver, ok := ParseVersion(out, minMinor, f.MaxMinor)
	if !ok || (f.RequiresPython != "" && !config.PythonAllows(f.RequiresPython, ver)) {
		return ver, false
	}
	return ver, true
}

func (f Finder) output(ctx context.Context, name string, args ...string) (string, error) {
	ctx, cancel := context.WithTimeout(ctx, 20*time.Second)
	defer cancel()
	cmd := winproc.HideWindow(exec.CommandContext(ctx, name, args...))
	cmd.Env = f.Env
	out, err := cmd.Output()
	return string(out), err
}

// Find returns the newest 3.x in [3.MinMinor, 3.MaxMinor) from the py launcher, else python.exe
// on PATH; a NoPythonError when neither qualifies.
func (f Finder) Find(ctx context.Context) (Base, error) {
	minMinor := f.MinMinor
	if minMinor <= 0 {
		minMinor = MinMinor
	}
	py := f.PyLaunch
	if py == "" {
		py, _ = exec.LookPath("py")
	}
	if py != "" {
		if out, err := f.output(ctx, py, "-0p"); err == nil {
			// newest first; one that fails the full check (a patch bound, !=) gives way to the next
			for _, c := range ParsePyCandidates(out, minMinor, f.MaxMinor) {
				if v, err := f.output(ctx, c.Path, "--version"); err == nil {
					if ver, ok := f.allows(v, minMinor); ok {
						return Base{Path: c.Path, Version: ver, From: "py"}, nil
					}
				}
			}
		}
	}
	python := f.Python
	if python == "" {
		python, _ = exec.LookPath("python.exe")
	}
	if python != "" {
		if v, err := f.output(ctx, python, "--version"); err == nil {
			if ver, ok := f.allows(v, minMinor); ok {
				return Base{Path: python, Version: ver, From: "PATH"}, nil
			}
		}
	}
	return Base{}, NoPythonError{Minor: minMinor, MaxMinor: f.MaxMinor, RequiresPython: f.RequiresPython}
}

// Request is one environment to make.
type Request struct {
	Dir          string // final folder (<config>\basalt-venv\<hash>)
	Requirements string // the install's requirements.txt, pyproject.toml or uv.lock
	SHA256       string // of the input (config.RequirementsSHA256 / PyprojectSHA256 / UVLockSHA256)
	Method       string // config.PyMethod*; "" = pip-requirements
	MinMinor     int    // lowest Python 3 minor; 0 = MinMinor
	MaxMinor     int    // first Python 3 minor no longer allowed; 0 = no limit
	// RequiresPython is pyproject.toml's requires-python ("" = none): the base's full version must satisfy it.
	RequiresPython string
	Dependencies   []string // pip-pyproject: the packages to install
	UV             string   // uv: uv.exe
}

// RequestFor is the Request that makes py's runner environment.
func RequestFor(py config.BasaltPy) Request {
	return Request{Dir: py.EnvDir, Requirements: py.Requirements, SHA256: py.SHA256, Method: py.Method,
		MinMinor: py.MinMinor, MaxMinor: py.MaxMinor, RequiresPython: py.RequiresPython, Dependencies: py.Dependencies, UV: py.UV}
}

// PyprojectRequirements is the file pip installs for a pip-pyproject environment, in its .tmp folder.
const PyprojectRequirements = "basalt-requirements.txt"

// Maker makes environments one at a time; a caller asking for a folder that is being made
// waits for that run and gets its result.
type Maker struct {
	Finder        Finder
	Env           []string      // venv / pip / uv environment; nil = inherit
	PipTimeout    time.Duration // 0 = DefaultPipTimeout
	RenameTimeout time.Duration // 0 = DefaultRenameTimeout

	mu     sync.Mutex // one make at a time
	callMu sync.Mutex
	calls  map[string]*call
}

type call struct {
	done chan struct{}
	err  error
	subs []func(string)
	mu   sync.Mutex
}

func (c *call) line(l string) {
	c.mu.Lock()
	subs := append([]func(string){}, c.subs...)
	c.mu.Unlock()
	for _, f := range subs {
		f(l)
	}
}

// Make makes req.Dir unless it is ready. log gets pip's, uv's and venv's lines. Cancelling ctx kills
// the running process tree and removes the .tmp folder (a waiting caller's cancel only stops
// its own wait). The error text is the failure text for the UI.
func (m *Maker) Make(ctx context.Context, req Request, log func(string)) error {
	if config.VenvReady(req.Dir, req.SHA256) {
		return nil
	}
	if log == nil {
		log = func(string) {}
	}
	key := strings.ToLower(req.Dir)
	m.callMu.Lock()
	if m.calls == nil {
		m.calls = map[string]*call{}
	}
	if c, ok := m.calls[key]; ok {
		c.mu.Lock()
		c.subs = append(c.subs, log)
		c.mu.Unlock()
		m.callMu.Unlock()
		select {
		case <-c.done:
			return c.err
		case <-ctx.Done():
			return context.Cause(ctx)
		}
	}
	c := &call{done: make(chan struct{}), subs: []func(string){log}}
	m.calls[key] = c
	m.callMu.Unlock()

	c.err = m.make(ctx, req, c.line)
	m.callMu.Lock()
	delete(m.calls, key)
	m.callMu.Unlock()
	close(c.done)
	return c.err
}

func (m *Maker) make(ctx context.Context, req Request, log func(string)) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if config.VenvReady(req.Dir, req.SHA256) { // made by an earlier run while we waited
		return nil
	}
	tmp := req.Dir + config.VenvTmpSuffix
	if err := RemoveAll(tmp); err != nil {
		return fmt.Errorf("cannot remove the leftover %s: %v", tmp, err)
	}
	ok := false
	defer func() {
		if !ok {
			RemoveAll(tmp)
		}
	}()
	finder := m.Finder
	if req.MinMinor > 0 {
		finder.MinMinor = req.MinMinor
	}
	if req.MaxMinor > 0 {
		finder.MaxMinor = req.MaxMinor
	}
	if req.RequiresPython != "" {
		finder.RequiresPython = req.RequiresPython
	}
	if req.Method == config.PyMethodUV && req.UV == "" {
		return errors.New("uv.exe is not on PATH: install uv to make the environment from uv.lock")
	}
	base, err := finder.Find(ctx)
	if err != nil {
		return err
	}
	how := "pip, " + filepath.Base(req.Requirements)
	if req.Method == config.PyMethodUV {
		how = "uv, " + filepath.Base(req.Requirements)
	}
	log(fmt.Sprintf("Python environment for Basalt: %s (Python %s from %s; %s)", req.Dir, base.Version, base.From, how))
	if err := os.MkdirAll(filepath.Dir(req.Dir), 0o755); err != nil {
		return err
	}
	limit := m.PipTimeout
	if limit <= 0 {
		limit = DefaultPipTimeout
	}
	if req.Method == config.PyMethodUV {
		// uv makes the venv itself, outside the install; nothing is written to the install
		env := append(append([]string{}, m.env()...), "UV_PROJECT_ENVIRONMENT="+tmp)
		if err := m.runIn(ctx, limit, log, filepath.Dir(req.Requirements), env, req.UV, "sync", "--frozen", "--no-dev",
			"--no-install-project", "--no-python-downloads", "--python", base.Path); err != nil {
			return fmt.Errorf("uv sync failed: %w", err)
		}
	} else {
		if err := m.run(ctx, 0, log, base.Path, "-m", "venv", tmp); err != nil {
			return fmt.Errorf("python -m venv failed: %w", err)
		}
		file := req.Requirements
		if req.Method == config.PyMethodPipPyproject {
			file = filepath.Join(tmp, PyprojectRequirements)
			var b strings.Builder
			for _, d := range req.Dependencies {
				b.WriteString(d + "\n")
			}
			if err := os.WriteFile(file, []byte(b.String()), 0o644); err != nil {
				return err
			}
		}
		if err := m.run(ctx, limit, log, config.VenvPython(tmp), "-m", "pip", "install", "--disable-pip-version-check",
			"--no-input", "-r", file); err != nil {
			return fmt.Errorf("pip install failed: %w", err)
		}
	}
	mk := config.VenvMarker{RequirementsSHA256: req.SHA256, Method: req.Method, Python: base.Path, PythonVersion: base.Version, Created: time.Now()}
	if err := os.WriteFile(filepath.Join(tmp, config.VenvMarkerName), config.MarshalVenvMarker(mk), 0o644); err != nil {
		return err
	}
	RemoveAll(req.Dir) // an unfinished or stale folder without a valid marker
	wait := m.RenameTimeout
	if wait <= 0 {
		wait = DefaultRenameTimeout
	}
	if err := rename(ctx, tmp, req.Dir, wait); err != nil {
		return fmt.Errorf("cannot rename %s: %w", tmp, err)
	}
	ok = true
	log("Python environment ready")
	return nil
}

// errLine is the failure text of a process: its last "ERROR:" (pip) or "error:" (uv) line, else
// its last line.
type errLine struct {
	mu        sync.Mutex
	last, err string
}

func (e *errLine) add(l string) {
	t := strings.TrimSpace(l)
	if t == "" {
		return
	}
	e.mu.Lock()
	e.last = t
	if strings.HasPrefix(t, "ERROR:") || strings.HasPrefix(t, "error:") {
		e.err = t
	}
	e.mu.Unlock()
}

func (e *errLine) text() string {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.err != "" {
		return e.err
	}
	return e.last
}

func (m *Maker) env() []string {
	if m.Env != nil {
		return m.Env
	}
	return os.Environ()
}

// run starts name with args, sends its output lines to log and waits. ctx cancel or the limit
// kills the process tree.
func (m *Maker) run(ctx context.Context, limit time.Duration, log func(string), name string, args ...string) error {
	return m.runIn(ctx, limit, log, "", m.Env, name, args...)
}

// runIn is run with a working folder ("" = inherit) and an environment (nil = inherit).
func (m *Maker) runIn(ctx context.Context, limit time.Duration, log func(string), dir string, env []string, name string, args ...string) error {
	cmd := winproc.HideWindow(exec.Command(name, args...))
	cmd.Env, cmd.Dir = env, dir
	r, w := io.Pipe()
	cmd.Stdout, cmd.Stderr = w, w
	if err := cmd.Start(); err != nil {
		w.Close()
		return err
	}
	var el errLine
	drained := make(chan struct{})
	go func() {
		defer close(drained)
		sc := bufio.NewScanner(r)
		sc.Buffer(make([]byte, 64<<10), 1<<20)
		for sc.Scan() {
			el.add(sc.Text())
			log(sc.Text())
		}
		io.Copy(io.Discard, r)
	}()
	waited := make(chan error, 1)
	go func() { waited <- cmd.Wait(); w.Close() }()
	var timeout <-chan time.Time
	if limit > 0 {
		t := time.NewTimer(limit)
		defer t.Stop()
		timeout = t.C
	}
	var err error
	select {
	case err = <-waited:
	case <-ctx.Done():
		killTree(cmd)
		<-waited
		<-drained
		return context.Cause(ctx)
	case <-timeout:
		killTree(cmd)
		<-waited
		<-drained
		return fmt.Errorf("no result after %s", limit)
	}
	<-drained
	if err != nil {
		if t := el.text(); t != "" {
			return errors.New(t)
		}
		return err
	}
	return nil
}

func killTree(cmd *exec.Cmd) {
	if runtime.GOOS == "windows" {
		kctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		winproc.HideWindow(exec.CommandContext(kctx, "taskkill", "/PID", strconv.Itoa(cmd.Process.Pid), "/T", "/F")).Run()
	}
	cmd.Process.Kill()
}

// Env is one runner environment on disk.
type Env struct {
	Hash    string             `json:"hash"`
	Dir     string             `json:"dir"`
	Bytes   int64              `json:"bytes"`
	Ready   bool               `json:"ready"`
	Marker  *config.VenvMarker `json:"marker,omitempty"`
	Pending bool               `json:"pending,omitempty"` // a .tmp folder (being made, or a leftover)
}

// List returns the environments under root (sorted by name).
func List(root string) []Env {
	es, _ := os.ReadDir(root)
	out := []Env{}
	for _, e := range es {
		if !e.IsDir() {
			continue
		}
		if v, ok := readEnv(root, e.Name()); ok {
			out = append(out, v)
		}
	}
	return out
}

// readEnv reads one folder of root; false when it is gone since the listing (renamed, removed).
func readEnv(root, name string) (Env, bool) {
	diskMu.RLock()
	defer diskMu.RUnlock()
	dir := filepath.Join(root, name)
	if _, err := os.Stat(dir); err != nil {
		return Env{}, false
	}
	v := Env{Hash: strings.TrimSuffix(name, config.VenvTmpSuffix), Dir: dir, Bytes: dirBytes(dir),
		Pending: strings.HasSuffix(strings.ToLower(name), config.VenvTmpSuffix)}
	if mk, err := config.ReadVenvMarker(dir); err == nil && !v.Pending {
		v.Marker = mk
		v.Ready = config.VenvReady(dir, mk.RequirementsSHA256)
	}
	return v, true
}

func dirBytes(dir string) int64 {
	var n int64
	filepath.WalkDir(dir, func(p string, d os.DirEntry, err error) error {
		if err == nil && !d.IsDir() {
			if info, err := d.Info(); err == nil {
				n += info.Size()
			}
		}
		return nil
	})
	return n
}
