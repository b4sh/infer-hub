package app

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"infer-hub/internal/config"
	"infer-hub/internal/pyenv"
	"infer-hub/internal/pyenv/fakepy"
	"infer-hub/internal/supervisor"
)

type venvEnv struct {
	*env
	pipLog string
	envDir string
}

// basaltVenvEnv is basaltEnv with a requirements.txt in the install, no .venv, and the app's
// Python maker on the fake Python (kv: FAKE_* for it).
func basaltVenvEnv(t *testing.T, kv ...string) *venvEnv {
	t.Helper()
	e := basaltEnv(t, "FAKE_ARGS_FILE="+filepath.Join(t.TempDir(), "args.jsonl"))
	st := e.app.Settings()
	top := config.BasaltTop(st.BasaltExe)
	os.WriteFile(filepath.Join(top, "requirements.txt"), []byte("jinja2==3.1.6\r\n"), 0o644)
	dir := t.TempDir()
	py, err := fakepy.Install(filepath.Join(dir, "Python313", "python.exe"))
	if err != nil {
		t.Fatal(err)
	}
	launcher, _ := fakepy.Install(filepath.Join(dir, "py.exe"))
	v := &venvEnv{env: e, pipLog: filepath.Join(dir, "pip.log")}
	env := fakepy.Env(append([]string{"FAKE_PY_SELF=" + py, "FAKE_PIP_LOG=" + v.pipLog}, kv...)...)
	e.app.pyMaker = &pyenv.Maker{Finder: pyenv.Finder{Env: env, PyLaunch: launcher, Python: filepath.Join(dir, "none.exe")}, Env: env}
	r, rerr := e.store.ResolveBasaltPython(st)
	if rerr != nil || r.Source != config.PySourceRunner || r.Ready {
		t.Fatalf("%+v %v", r, rerr)
	}
	v.envDir = r.EnvDir
	e.app.refreshBasaltPy() // the check as at app start, with requirements.txt in place
	return v
}

func (v *venvEnv) pipRuns() int {
	b, _ := os.ReadFile(v.pipLog)
	return strings.Count(string(b), "\n")
}

func (v *venvEnv) wait(t *testing.T, states ...supervisor.State) supervisor.Status {
	t.Helper()
	var st supervisor.Status
	waitFor(t, "state", func() bool {
		st = v.app.sup.Status()
		return slices.Contains(states, st.State)
	})
	return st
}

// Stage 22.5: the first start makes the environment (step "preparing Python", pip's lines in
// the log) and passes it as --python; the second start reuses it.
func TestBasaltStartMakesPython(t *testing.T) {
	v := basaltVenvEnv(t, "FAKE_PIP_SLEEP_MS=700")
	if err := v.app.StartServer("b-default"); err != nil {
		t.Fatal(err)
	}
	var step string
	waitFor(t, "step", func() bool {
		if r := v.app.sup.Status().Run; r != nil {
			step = r.Step
		}
		return step != ""
	})
	if step != supervisor.PrepareStep {
		t.Fatalf("step %q", step)
	}
	st := v.wait(t, supervisor.Ready, supervisor.Failed)
	if st.State != supervisor.Ready {
		t.Fatalf("%+v\n%s", st.LastError, strings.Join(v.app.LogTail(30), "\n"))
	}
	py := config.VenvPython(v.envDir)
	if i := slices.Index(st.Run.Argv, "--python"); i < 0 || st.Run.Argv[i+1] != py {
		t.Fatalf("argv %v, want --python %s", st.Run.Argv, py)
	}
	if !slices.ContainsFunc(v.app.LogTail(-1), func(l string) bool { return strings.Contains(l, "Successfully installed") }) {
		t.Fatal("pip lines not in the log")
	}
	if v.pipRuns() != 1 || !config.VenvReady(v.envDir, mustSHA(t, v)) {
		t.Fatalf("pip runs %d", v.pipRuns())
	}
	v.app.StopServer()
	if err := v.app.StartServer("b-default"); err != nil {
		t.Fatal(err)
	}
	if st := v.wait(t, supervisor.Ready, supervisor.Failed); st.State != supervisor.Ready || v.pipRuns() != 1 {
		t.Fatalf("second start %+v, pip runs %d", st.LastError, v.pipRuns())
	}
	v.app.StopServer()
}

func mustSHA(t *testing.T, v *venvEnv) string {
	t.Helper()
	r, err := v.store.ResolveBasaltPython(v.app.Settings())
	if err != nil {
		t.Fatal(err)
	}
	return r.SHA256
}

// A pip failure is a start failure with pip's text; no environment and no .tmp are left.
func TestBasaltStartPythonFailure(t *testing.T) {
	v := basaltVenvEnv(t, "FAKE_PIP_EXIT=1")
	if err := v.app.StartServer("b-default"); err != nil {
		t.Fatal(err)
	}
	st := v.wait(t, supervisor.Failed, supervisor.Ready)
	if st.State != supervisor.Failed || st.LastError.Kind != supervisor.KindPrepare ||
		!strings.Contains(st.LastError.Message, "No matching distribution found for jinja2==3.1.6") {
		t.Fatalf("%+v", st.LastError)
	}
	for _, d := range []string{v.envDir, v.envDir + config.VenvTmpSuffix} {
		if _, err := os.Stat(d); !os.IsNotExist(err) {
			t.Fatalf("%s left", d)
		}
	}
}

// Stop while pip runs cancels it: state stopped, no environment, no .tmp.
func TestBasaltStartPythonStop(t *testing.T) {
	v := basaltVenvEnv(t, "FAKE_PIP_SLEEP_MS=20000")
	if err := v.app.StartServer("b-default"); err != nil {
		t.Fatal(err)
	}
	waitFor(t, "pip", func() bool {
		return slices.ContainsFunc(v.app.LogTail(-1), func(l string) bool { return strings.Contains(l, "Downloading") })
	})
	t0 := time.Now()
	v.app.StopServer()
	st := v.app.sup.Status()
	if st.State != supervisor.Stopped || st.LastError != nil || time.Since(t0) > 5*time.Second {
		t.Fatalf("%+v after %s", st, time.Since(t0))
	}
	for _, d := range []string{v.envDir, v.envDir + config.VenvTmpSuffix} {
		if _, err := os.Stat(d); !os.IsNotExist(err) {
			t.Fatalf("%s left", d)
		}
	}
}

// Stage 22.6: Settings shows the Python and its source; Prepare makes the environment in the
// background (409 while the server runs); the list shows size and use; delete only unused.
func TestBasaltPythonPrepareListDelete(t *testing.T) {
	v := basaltVenvEnv(t)
	ctx := context.Background()
	s := v.app.BasaltPythonState(ctx)
	if s.Source != config.PySourceRunner || s.Ready || s.Version != "" || len(s.Envs) != 0 || s.Prepare != nil {
		t.Fatalf("before: %+v", s)
	}
	if c := v.app.SetupState().Basalt; c.PythonSource != config.PySourceRunner || c.PythonReady {
		t.Fatalf("setup check %+v", c)
	}
	// 409 while a server runs (the ninfer profile)
	if err := v.app.StartServer("m-default"); err != nil {
		t.Fatal(err)
	}
	v.waitState(t, supervisor.Ready)
	_, e := v.app.PreparePython()
	kindOf(t, e, 409, KindConflict)
	v.app.StopServer()

	if _, e := v.app.PreparePython(); e != nil {
		t.Fatal(e.Message)
	}
	waitFor(t, "prepare done", func() bool { p := v.app.BasaltPythonState(ctx).Prepare; return p != nil && !p.Running })
	s = v.app.BasaltPythonState(ctx)
	if !s.Ready || s.Prepare.Error != "" || !slices.ContainsFunc(s.Prepare.Lines, func(l string) bool { return strings.Contains(l, "Successfully installed") }) ||
		len(s.Envs) != 1 || !s.Envs[0].InUse || !s.Envs[0].Ready || s.Envs[0].Bytes == 0 {
		t.Fatalf("after: %+v", s)
	}
	if len(v.events.find(SrcApp, EvPythonPrepare)) < 2 {
		t.Fatal("no progress events")
	}
	if c := v.app.SetupState().Basalt; !c.PythonReady || c.PythonVersion != "3.13.1" || c.Python != config.VenvPython(v.envDir) {
		t.Fatalf("setup check after prepare %+v", c)
	}
	// ready: prepare is a no-op
	if _, e := v.app.PreparePython(); e != nil || v.pipRuns() != 1 {
		t.Fatalf("%v, pip runs %d", e, v.pipRuns())
	}
	kindOf(t, v.app.DeletePythonEnv(s.Envs[0].Hash), 409, KindConflict)
	kindOf(t, v.app.DeletePythonEnv("nope"), 404, KindNotFound)
	kindOf(t, v.app.DeletePythonEnv(`..\x`), 400, KindInvalid)
	// another environment (other requirements) is not in use and can go
	other := filepath.Join(v.store.BasaltVenvRoot(), "0123456789ab")
	os.MkdirAll(filepath.Join(other, "Scripts"), 0o755)
	os.WriteFile(filepath.Join(other, "Scripts", "python.exe"), []byte("x"), 0o644)
	if s := v.app.BasaltPythonState(ctx); len(s.Envs) != 2 || s.Envs[0].InUse || s.Envs[0].Ready {
		t.Fatalf("two envs: %+v", s.Envs)
	}
	if e := v.app.DeletePythonEnv("0123456789ab"); e != nil {
		t.Fatal(e.Message)
	}
	if _, err := os.Stat(other); !os.IsNotExist(err) {
		t.Fatal("not deleted")
	}
	// a set basaltPython: nothing to prepare
	b, _ := json.Marshal(map[string]any{"basaltPython": config.VenvPython(v.envDir)})
	if _, e := v.app.UpdateSettings(ctx, b); e != nil {
		t.Fatal(e.Message)
	}
	_, e = v.app.PreparePython()
	kindOf(t, e, 409, KindConflict)
}

// Stage 37.6: a Basalt 0.8.0+ install (pyproject.toml + uv.lock, no requirements.txt): the setup
// check and /api/basalt/python name the file and method; a start makes the environment with uv
// (fake), or with pip from pyproject.toml when uv is not found; an invalid pyproject.toml is the
// check's error.
func TestBasaltPythonFromPyproject(t *testing.T) {
	e := basaltEnv(t, "FAKE_ARGS_FILE="+filepath.Join(t.TempDir(), "args.jsonl"))
	st := e.app.Settings()
	top := config.BasaltTop(st.BasaltExe)
	os.WriteFile(filepath.Join(top, "pyproject.toml"), []byte("[project]\nrequires-python = \">=3.12\"\ndependencies = [\"numpy==2.5.3\"]\n"), 0o644)
	os.WriteFile(filepath.Join(top, "uv.lock"), []byte("version = 1\n"), 0o644)
	dir := t.TempDir()
	py, _ := fakepy.Install(filepath.Join(dir, "Python313", "python.exe"))
	launcher, _ := fakepy.Install(filepath.Join(dir, "py.exe"))
	uv, _ := fakepy.Install(filepath.Join(dir, "uv", "uv.exe"))
	uvLog, pipLog := filepath.Join(dir, "uv.log"), filepath.Join(dir, "pip.log")
	env := fakepy.Env("FAKE_PY_SELF="+py, "FAKE_PIP_LOG="+pipLog, "FAKE_UV_LOG="+uvLog)
	e.app.pyMaker = &pyenv.Maker{Finder: pyenv.Finder{Env: env, PyLaunch: launcher, Python: filepath.Join(dir, "none.exe")}, Env: env}
	found := uv
	e.store.LookUV = func() string { return found }
	e.app.refreshBasaltPy()

	c := e.app.SetupState().Basalt
	if !c.OK || c.PythonSource != config.PySourceRunner || c.PythonReady || c.PythonMethod != config.PyMethodUV ||
		c.PythonRequirements != filepath.Join(top, "uv.lock") {
		t.Fatalf("setup check %+v", c)
	}
	b, _ := json.Marshal(e.app.BasaltPythonState(context.Background()))
	if !strings.Contains(string(b), `"method":"uv"`) || !strings.Contains(string(b), `"minMinor":12`) || strings.Contains(string(b), "numpy") {
		t.Fatalf("state %s", b)
	}
	if err := e.app.StartServer("b-default"); err != nil {
		t.Fatal(err)
	}
	var s supervisor.Status
	waitFor(t, "start", func() bool {
		s = e.app.sup.Status()
		return s.State == supervisor.Ready || s.State == supervisor.Failed
	})
	if s.State != supervisor.Ready {
		t.Fatalf("%+v\n%s", s.LastError, strings.Join(e.app.LogTail(30), "\n"))
	}
	r, _ := e.store.ResolveBasaltPython(st)
	if i := slices.Index(s.Run.Argv, "--python"); i < 0 || s.Run.Argv[i+1] != config.VenvPython(r.EnvDir) || !r.Ready {
		t.Fatalf("argv %v, resolved %+v", s.Run.Argv, r)
	}
	if ub, _ := os.ReadFile(uvLog); strings.Count(string(ub), "\n") != 1 {
		t.Fatalf("uv runs %q", ub)
	}
	if _, err := os.Stat(pipLog); !os.IsNotExist(err) {
		t.Fatal("pip ran")
	}
	if !slices.ContainsFunc(e.app.LogTail(-1), func(l string) bool { return strings.Contains(l, "uv, uv.lock") }) {
		t.Fatal("uv lines not in the log")
	}
	e.app.StopServer()
	envs := e.app.BasaltPythonState(context.Background()).Envs
	if len(envs) != 1 || envs[0].Marker == nil || envs[0].Marker.Method != config.PyMethodUV || !envs[0].InUse {
		t.Fatalf("envs %+v", envs)
	}
	if c := e.app.SetupState().Basalt; !c.PythonReady || c.PythonMethod != config.PyMethodUV {
		t.Fatalf("setup check after %+v", c)
	}

	// uv gone: the made uv environment stays in use (it needs no uv to run)
	found = ""
	e.app.refreshBasaltPy()
	if c := e.app.SetupState().Basalt; !c.PythonReady || c.PythonMethod != config.PyMethodUV || c.Python != config.VenvPython(r.EnvDir) {
		t.Fatalf("uv env without uv %+v", c)
	}
	// ... and once it is gone too: pip from pyproject.toml, another environment
	os.RemoveAll(r.EnvDir)
	e.app.refreshBasaltPy()
	if c := e.app.SetupState().Basalt; c.PythonReady || c.PythonMethod != config.PyMethodPipPyproject || c.PythonRequirements != filepath.Join(top, "pyproject.toml") {
		t.Fatalf("pip-pyproject check %+v", c)
	}
	if _, e2 := e.app.PreparePython(); e2 != nil {
		t.Fatal(e2.Message)
	}
	waitFor(t, "prepare", func() bool { p := e.app.BasaltPythonState(context.Background()).Prepare; return p != nil && !p.Running })
	ps := e.app.BasaltPythonState(context.Background())
	if !ps.Ready || ps.Prepare.Error != "" || ps.Method != config.PyMethodPipPyproject || len(ps.Envs) != 1 {
		t.Fatalf("after pip prepare %+v", ps)
	}
	if pb, _ := os.ReadFile(pipLog); !strings.Contains(string(pb), pyenv.PyprojectRequirements) {
		t.Fatalf("pip args %q", pb)
	}

	// invalid pyproject.toml: the check's error
	os.WriteFile(filepath.Join(top, "pyproject.toml"), []byte("[project]\ndependencies = 5\n"), 0o644)
	e.app.refreshBasaltPy()
	if c := e.app.SetupState().Basalt; c.OK || !strings.HasPrefix(c.Error, "Python requirements: ") || !strings.Contains(c.Error, "pyproject.toml") {
		t.Fatalf("invalid check %+v", c)
	}
	if s := e.app.BasaltPythonState(context.Background()); !strings.Contains(s.Error, "project.dependencies must be an array of strings") {
		t.Fatalf("invalid state %+v", s)
	}
}
