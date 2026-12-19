package app

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"

	"infer-hub/internal/config"
	"infer-hub/internal/pyenv"
	"infer-hub/internal/winproc"
)

// EvPythonPrepare is the progress of a Settings "Prepare Python" run; Data PythonPrepare.
const EvPythonPrepare = "python-prepare"

const prepareLines = 200

// PythonPrepare is the state of the last "Prepare Python" run from Settings.
type PythonPrepare struct {
	Running    bool       `json:"running"`
	EnvDir     string     `json:"envDir"`
	Lines      []string   `json:"lines"`
	Error      string     `json:"error,omitempty"`
	StartedAt  time.Time  `json:"startedAt"`
	FinishedAt *time.Time `json:"finishedAt,omitempty"`
}

// PythonEnv is one runner environment with whether the current settings use it.
type PythonEnv struct {
	pyenv.Env
	InUse bool `json:"inUse"`
}

// BasaltPython is GET /api/basalt/python: the Python a Basalt start uses and where it comes
// from (§3.5), its version (empty when it is still to be made or does not answer), the
// runner's environments and the last prepare run.
type BasaltPython struct {
	config.BasaltPy
	Version string         `json:"version,omitempty"`
	Error   string         `json:"error,omitempty"` // requirements.txt / pyproject.toml / uv.lock unreadable or invalid
	Envs    []PythonEnv    `json:"envs"`
	Prepare *PythonPrepare `json:"prepare,omitempty"`
}

type prepareRun struct {
	state  PythonPrepare
	cancel context.CancelFunc
	done   chan struct{}
}

// pythonVersion runs `python --version` ("" when it fails).
func pythonVersion(ctx context.Context, py string, env []string) string {
	if py == "" {
		return ""
	}
	if info, err := os.Stat(py); err != nil || !info.Mode().IsRegular() {
		return ""
	}
	ctx, cancel := context.WithTimeout(ctx, 15*time.Second)
	defer cancel()
	cmd := winproc.HideWindow(exec.CommandContext(ctx, py, "--version"))
	cmd.Env = env
	out, err := cmd.CombinedOutput()
	if err != nil {
		return ""
	}
	return strings.TrimSpace(strings.TrimPrefix(strings.TrimSpace(string(out)), "Python"))
}

// basaltPyCheck fills a Basalt path check's Python fields (no-op when the check failed).
func (a *App) basaltPyCheck(ctx context.Context, st config.Settings, c *PathCheck) {
	if !c.OK {
		return
	}
	py, err := a.store.ResolveBasaltPython(st)
	if err != nil {
		*c = PathCheck{Error: "Python requirements: " + err.Error()}
		return
	}
	c.Python, c.PythonSource, c.PythonReady, c.PythonVersion = py.Path, py.Source, py.Ready, ""
	c.PythonRequirements, c.PythonMethod = py.Requirements, py.Method
	if py.Ready {
		c.PythonVersion = pythonVersion(ctx, py.Path, a.pyMaker.Env)
	}
}

// refreshBasaltPy updates the Python fields of the stored setup check after an environment was
// made or removed, and tells the UI (settings event).
func (a *App) refreshBasaltPy() {
	st := a.Settings()
	a.mu.Lock()
	c := a.setup.Basalt
	a.mu.Unlock()
	a.basaltPyCheck(context.Background(), st, &c)
	a.mu.Lock()
	a.setup.Basalt = c
	setup := a.setup
	a.mu.Unlock()
	res := &SettingsResult{Settings: st, Setup: setup}
	a.fillStartWithWindows(res)
	a.emit(SrcApp, EvSettings, res)
}

// BasaltPythonState resolves the Python for the current settings and lists the environments.
func (a *App) BasaltPythonState(ctx context.Context) BasaltPython {
	st := a.Settings()
	res := BasaltPython{Envs: []PythonEnv{}}
	py, err := a.store.ResolveBasaltPython(st)
	if err != nil {
		res.Error = "Python requirements: " + err.Error()
	} else {
		res.BasaltPy = py
		if py.Ready {
			res.Version = pythonVersion(ctx, py.Path, a.pyMaker.Env)
		}
	}
	for _, e := range pyenv.List(a.store.BasaltVenvRoot()) {
		res.Envs = append(res.Envs, PythonEnv{Env: e, InUse: py.EnvDir != "" && strings.EqualFold(filepath.Clean(e.Dir), filepath.Clean(py.EnvDir))})
	}
	a.mu.Lock()
	if a.prepare != nil {
		p := a.prepare.state
		p.Lines = append([]string{}, p.Lines...)
		res.Prepare = &p
	}
	a.mu.Unlock()
	return res
}

func (a *App) preparing() bool {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.prepare != nil && a.prepare.state.Running
}

// PreparePython makes the runner environment the current settings need, in the background
// (progress: EvPythonPrepare events and BasaltPythonState). 409 while a server runs or a
// prepare runs, or when the settings do not use a runner environment; a ready one is a no-op.
func (a *App) PreparePython() (*BasaltPython, *Error) {
	a.opMu.Lock()
	defer a.opMu.Unlock()
	if a.serverBusy() {
		return nil, errf(409, KindConflict, "stop the server first")
	}
	if a.preparing() {
		return nil, errf(409, KindConflict, "the Python environment is already being prepared")
	}
	st := a.Settings()
	if st.BasaltExe == "" {
		return nil, errf(409, KindSetup, "set basalt.exe in Settings")
	}
	py, err := a.store.ResolveBasaltPython(st)
	if err != nil {
		return nil, errf(500, "", "Basalt's Python requirements: %v", err)
	}
	if py.Source != config.PySourceRunner {
		return nil, errf(409, KindConflict, "this Basalt install does not use a Python environment of the runner (%s)", sourceText(py.Source))
	}
	if !py.Ready {
		ctx, cancel := context.WithCancel(context.Background())
		run := &prepareRun{state: PythonPrepare{Running: true, EnvDir: py.EnvDir, Lines: []string{}, StartedAt: time.Now()},
			cancel: cancel, done: make(chan struct{})}
		a.mu.Lock()
		if a.closed {
			a.mu.Unlock()
			cancel()
			return nil, errf(409, KindConflict, "shutting down")
		}
		a.prepare = run
		a.mu.Unlock()
		go func() {
			defer close(run.done)
			defer cancel()
			err := a.pyMaker.Make(ctx, pyenv.RequestFor(py), func(l string) {
				a.mu.Lock()
				s := &run.state
				s.Lines = append(s.Lines, l)
				if n := len(s.Lines) - prepareLines; n > 0 {
					s.Lines = append([]string{}, s.Lines[n:]...)
				}
				a.mu.Unlock()
				a.emit(SrcApp, EvPythonPrepare, map[string]any{"line": l})
			})
			a.refreshBasaltPy() // before Running ends: who sees the end sees the new setup check
			now := time.Now()
			a.mu.Lock()
			run.state.Running, run.state.FinishedAt = false, &now
			if err != nil {
				run.state.Error = err.Error()
			}
			a.mu.Unlock()
			a.emit(SrcApp, EvPythonPrepare, map[string]any{"done": true, "error": run.state.Error})
		}()
	}
	res := a.BasaltPythonState(context.Background())
	return &res, nil
}

// cancelPrepare stops a running prepare and waits for it (Shutdown).
func (a *App) cancelPrepare() {
	a.mu.Lock()
	run := a.prepare
	a.mu.Unlock()
	if run != nil {
		run.cancel()
		<-run.done
	}
}

// DeletePythonEnv removes a runner environment the current settings do not use (409 when in
// use or while a server or a prepare runs; 404 when there is none of that name).
func (a *App) DeletePythonEnv(hash string) *Error {
	a.opMu.Lock()
	defer a.opMu.Unlock()
	if a.serverBusy() || a.preparing() {
		return errf(409, KindConflict, "wait until the server is stopped and no Python environment is being prepared")
	}
	if hash == "" || strings.ContainsAny(hash, `\/:.`) {
		return errf(400, KindInvalid, "bad environment name %q", hash)
	}
	st := a.BasaltPythonState(context.Background())
	for _, e := range st.Envs {
		if !strings.EqualFold(filepath.Base(e.Dir), hash) && !(e.Pending && strings.EqualFold(e.Hash, hash)) {
			continue
		}
		if e.InUse && !e.Pending {
			return errf(409, KindConflict, "environment %s is used by the current Basalt install", hash)
		}
		if err := pyenv.RemoveAll(e.Dir); err != nil {
			return errf(500, "", "%v", err)
		}
		a.refreshBasaltPy()
		return nil
	}
	return errf(404, KindNotFound, "no Python environment %q", hash)
}

func sourceText(s string) string {
	switch s {
	case config.PySourceSetting:
		return "basaltPython is set"
	case config.PySourceInstall:
		return "the install has its own .venv"
	}
	return "no requirements.txt or pyproject.toml in the install"
}
