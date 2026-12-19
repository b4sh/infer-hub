package config

import (
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestRequirementsSHA256(t *testing.T) {
	dir := t.TempDir()
	lf, crlf := filepath.Join(dir, "lf.txt"), filepath.Join(dir, "crlf.txt")
	os.WriteFile(lf, []byte("numpy==2.5.3\njinja2==3.1.6\n"), 0o644)
	os.WriteFile(crlf, []byte("numpy==2.5.3\r\njinja2==3.1.6\r\n"), 0o644)
	a, err := RequirementsSHA256(lf)
	if err != nil {
		t.Fatal(err)
	}
	b, _ := RequirementsSHA256(crlf)
	if a != b || len(a) != 64 || VenvHash(a) != a[:12] {
		t.Fatalf("%s %s", a, b)
	}
	if _, err := RequirementsSHA256(filepath.Join(dir, "missing")); !os.IsNotExist(err) {
		t.Fatalf("missing: %v", err)
	}
}

// fakeInstall makes <dir>\bin\basalt.exe and, when req != "", requirements.txt.
func fakeInstall(t *testing.T, req string) string {
	t.Helper()
	top := filepath.Join(t.TempDir(), "basalt")
	touch(t, filepath.Join(top, "bin", "basalt.exe"))
	if req != "" {
		os.WriteFile(filepath.Join(top, "requirements.txt"), []byte(req), 0o644)
	}
	return filepath.Join(top, "bin", "basalt.exe")
}

func makeVenv(t *testing.T, dir, sha string) {
	t.Helper()
	touch(t, VenvPython(dir))
	os.WriteFile(filepath.Join(dir, VenvMarkerName), MarshalVenvMarker(VenvMarker{RequirementsSHA256: sha,
		Python: `C:\py\python.exe`, PythonVersion: "3.13.1", Created: time.Now()}), 0o644)
}

func TestResolveBasaltPython(t *testing.T) {
	s := newStore(t)
	exe := fakeInstall(t, "jinja2==3.1.6\n")
	sha, _ := RequirementsSHA256(filepath.Join(BasaltTop(exe), "requirements.txt"))

	// runner environment, not made yet
	r, err := s.ResolveBasaltPython(Settings{BasaltExe: exe})
	if err != nil || r.Source != PySourceRunner || r.Ready || r.SHA256 != sha ||
		r.EnvDir != filepath.Join(s.Dir, "basalt-venv", sha[:12]) || r.Path != VenvPython(r.EnvDir) {
		t.Fatalf("%+v %v", r, err)
	}
	// a .tmp leftover and a marker of another hash are not ready
	makeVenv(t, r.EnvDir+VenvTmpSuffix, sha)
	if VenvReady(r.EnvDir+VenvTmpSuffix, sha) {
		t.Fatal(".tmp ready")
	}
	makeVenv(t, r.EnvDir, "0000"+sha[4:])
	if r, _ := s.ResolveBasaltPython(Settings{BasaltExe: exe}); r.Ready {
		t.Fatal("other hash ready")
	}
	os.WriteFile(filepath.Join(r.EnvDir, VenvMarkerName), []byte("{broken"), 0o644)
	if VenvReady(r.EnvDir, sha) {
		t.Fatal("broken marker ready")
	}
	makeVenv(t, r.EnvDir, sha)
	if r, _ := s.ResolveBasaltPython(Settings{BasaltExe: exe}); !r.Ready {
		t.Fatalf("not ready: %+v", r)
	}
	os.Remove(VenvPython(r.EnvDir))
	if VenvReady(r.EnvDir, sha) {
		t.Fatal("ready without python.exe")
	}

	// the install's .venv wins over the runner's
	touch(t, BasaltDefaultPython(exe))
	if r, _ := s.ResolveBasaltPython(Settings{BasaltExe: exe}); r.Source != PySourceInstall || r.Path != BasaltDefaultPython(exe) || !r.Ready {
		t.Fatalf("%+v", r)
	}
	// the setting wins over everything
	if r, _ := s.ResolveBasaltPython(Settings{BasaltExe: exe, BasaltPython: `C:\my\python.exe`}); r.Source != PySourceSetting || r.Path != `C:\my\python.exe` {
		t.Fatalf("%+v", r)
	}
	// no requirements.txt: no --python
	if r, err := s.ResolveBasaltPython(Settings{BasaltExe: fakeInstall(t, "")}); err != nil || r.Source != PySourceNone || r.Path != "" {
		t.Fatalf("%+v %v", r, err)
	}
	if r, _ := s.ResolveBasaltPython(Settings{}); r.Source != PySourceNone {
		t.Fatalf("%+v", r)
	}
}

// pyprojectInstall makes <dir>\bin\basalt.exe with the 0.9.0 pyproject.toml and, when lock != "",
// a uv.lock with that text.
func pyprojectInstall(t *testing.T, lock string) string {
	t.Helper()
	exe := fakeInstall(t, "")
	b, err := os.ReadFile(filepath.Join("testdata", "pyproject-0.9.0.toml"))
	if err != nil {
		t.Fatal(err)
	}
	os.WriteFile(filepath.Join(BasaltTop(exe), "pyproject.toml"), b, 0o644)
	if lock != "" {
		os.WriteFile(filepath.Join(BasaltTop(exe), "uv.lock"), []byte(lock), 0o644)
	}
	return exe
}

// Stage 37.4: the requirements source and method.
func TestResolveBasaltPythonMethods(t *testing.T) {
	s := newStore(t)
	uv := ""
	s.LookUV = func() string { return uv }
	const lock = "version = 1\n[[package]]\nname = \"numpy\"\n"

	// pyproject.toml + uv.lock, uv found → uv
	exe := pyprojectInstall(t, lock)
	top := BasaltTop(exe)
	uv = `C:\uv\uv.exe`
	r, err := s.ResolveBasaltPython(Settings{BasaltExe: exe})
	wantUV, _ := UVLockSHA256(filepath.Join(top, "uv.lock"))
	if err != nil || r.Source != PySourceRunner || r.Method != PyMethodUV || r.UV != uv || r.SHA256 != wantUV ||
		r.Requirements != filepath.Join(top, "uv.lock") || r.MinMinor != 12 || r.Ready || r.Dependencies != nil ||
		r.EnvDir != s.BasaltVenvDir(wantUV) {
		t.Fatalf("uv: %+v %v", r, err)
	}
	// CRLF uv.lock: same hash
	os.WriteFile(filepath.Join(top, "uv.lock"), []byte(strings.ReplaceAll(lock, "\n", "\r\n")), 0o644)
	if r2, _ := s.ResolveBasaltPython(Settings{BasaltExe: exe}); r2.SHA256 != wantUV {
		t.Fatalf("CRLF uv.lock: %s", r2.SHA256)
	}
	// a made uv environment is not ready for pip-pyproject (another hash, another folder)
	makeVenv(t, r.EnvDir, r.SHA256)
	if r2, _ := s.ResolveBasaltPython(Settings{BasaltExe: exe}); !r2.Ready {
		t.Fatalf("uv env not ready: %+v", r2)
	}

	if r.RequiresPython != ">=3.12" {
		t.Fatalf("requires-python: %+v", r)
	}
	// uv gone from PATH: the made uv environment stays in use (it needs no uv to run)
	uv = ""
	if r2, err := s.ResolveBasaltPython(Settings{BasaltExe: exe}); err != nil || r2.Method != PyMethodUV || !r2.Ready ||
		r2.EnvDir != r.EnvDir || r2.UV != "" {
		t.Fatalf("ready uv env without uv: %+v %v", r2, err)
	}
	os.RemoveAll(r.EnvDir)

	// uv absent → pip-pyproject
	uv = ""
	p, err := s.ResolveBasaltPython(Settings{BasaltExe: exe})
	pp, _ := ReadPyproject(filepath.Join(top, "pyproject.toml"))
	if err != nil || p.Method != PyMethodPipPyproject || p.UV != "" || p.SHA256 != PyprojectSHA256(pp) || p.Ready ||
		p.Requirements != filepath.Join(top, "pyproject.toml") || p.MinMinor != 12 || len(p.Dependencies) != 9 ||
		p.EnvDir == r.EnvDir {
		t.Fatalf("pip-pyproject: %+v %v", p, err)
	}
	// no uv.lock, uv present → pip-pyproject
	uv = `C:\uv\uv.exe`
	exe2 := pyprojectInstall(t, "")
	if p2, _ := s.ResolveBasaltPython(Settings{BasaltExe: exe2}); p2.Method != PyMethodPipPyproject || p2.SHA256 != p.SHA256 {
		t.Fatalf("no uv.lock: %+v", p2)
	}
	// CRLF pyproject.toml: same hash
	b, _ := os.ReadFile(filepath.Join(BasaltTop(exe2), "pyproject.toml"))
	os.WriteFile(filepath.Join(BasaltTop(exe2), "pyproject.toml"), []byte(strings.ReplaceAll(strings.ReplaceAll(string(b), "\r\n", "\n"), "\n", "\r\n")), 0o644)
	if p2, _ := s.ResolveBasaltPython(Settings{BasaltExe: exe2}); p2.SHA256 != p.SHA256 {
		t.Fatalf("CRLF pyproject: %+v", p2)
	}

	// no dependencies (none listed, dynamic, no [project]) and no usable uv.lock → no runner environment
	for _, body := range []string{"[project]\ndependencies = []\n", "[project]\ndynamic = [\"dependencies\"]\n", "[tool.x]\na = 1\n"} {
		exe4 := fakeInstall(t, "")
		os.WriteFile(filepath.Join(BasaltTop(exe4), "pyproject.toml"), []byte(body), 0o644)
		if p4, err := s.ResolveBasaltPython(Settings{BasaltExe: exe4}); err != nil || p4.Source != PySourceNone || p4.Path != "" {
			t.Fatalf("%q: %+v %v", body, p4, err)
		}
		// with uv.lock and uv, uv decides
		os.WriteFile(filepath.Join(BasaltTop(exe4), "uv.lock"), []byte("version = 1\n"), 0o644)
		if p4, err := s.ResolveBasaltPython(Settings{BasaltExe: exe4}); err != nil || p4.Method != PyMethodUV {
			t.Fatalf("%q with uv.lock: %+v %v", body, p4, err)
		}
	}
	// an upper bound reaches BasaltPy
	exe5 := fakeInstall(t, "")
	os.WriteFile(filepath.Join(BasaltTop(exe5), "pyproject.toml"), []byte("[project]\nrequires-python = \">=3.12,<3.14\"\ndependencies = [\"a==1\"]\n"), 0o644)
	if p5, _ := s.ResolveBasaltPython(Settings{BasaltExe: exe5}); p5.MinMinor != 12 || p5.MaxMinor != 14 {
		t.Fatalf("range: %+v", p5)
	}

	// requirements.txt wins over pyproject.toml
	os.WriteFile(filepath.Join(top, "requirements.txt"), []byte("jinja2==3.1.6\n"), 0o644)
	q, err := s.ResolveBasaltPython(Settings{BasaltExe: exe})
	wantReq, _ := RequirementsSHA256(filepath.Join(top, "requirements.txt"))
	if err != nil || q.Method != PyMethodPipRequirements || q.SHA256 != wantReq || q.MinMinor != 10 {
		t.Fatalf("requirements.txt: %+v %v", q, err)
	}

	// invalid / unreadable pyproject.toml → error naming the file
	exe3 := fakeInstall(t, "")
	os.WriteFile(filepath.Join(BasaltTop(exe3), "pyproject.toml"), []byte("[project]\ndependencies = 5\n"), 0o644)
	if _, err := s.ResolveBasaltPython(Settings{BasaltExe: exe3}); err == nil || !strings.Contains(err.Error(), "pyproject.toml") ||
		!strings.Contains(err.Error(), "project.dependencies must be an array of strings") {
		t.Fatalf("invalid: %v", err)
	}
	// a requires-python no Python satisfies → error naming the file, also with uv.lock and uv
	os.WriteFile(filepath.Join(BasaltTop(exe3), "pyproject.toml"), []byte("[project]\nrequires-python = \">=3.13,<3.13\"\ndependencies = [\"a==1\"]\n"), 0o644)
	os.WriteFile(filepath.Join(BasaltTop(exe3), "uv.lock"), []byte("version = 1\n"), 0o644)
	if _, err := s.ResolveBasaltPython(Settings{BasaltExe: exe3}); err == nil || !strings.Contains(err.Error(), "pyproject.toml") ||
		!strings.Contains(err.Error(), "allows no Python 3.10 or newer") {
		t.Fatalf("empty range: %v", err)
	}
	os.Remove(filepath.Join(BasaltTop(exe3), "uv.lock"))
	os.Remove(filepath.Join(BasaltTop(exe3), "pyproject.toml"))
	os.Mkdir(filepath.Join(BasaltTop(exe3), "pyproject.toml"), 0o755) // a folder: unreadable
	if _, err := s.ResolveBasaltPython(Settings{BasaltExe: exe3}); err == nil {
		t.Fatal("unreadable: no error")
	}
}

// The 0.7.0 requirements.txt keeps its hash (existing environments stay valid), and an old marker
// without a method is ready.
func TestRequirementsHashUnchanged(t *testing.T) {
	f := filepath.Join(t.TempDir(), "requirements.txt")
	os.WriteFile(f, []byte("jinja2==3.1.6\n"), 0o644)
	got, _ := RequirementsSHA256(f)
	sum := sha256.Sum256([]byte("jinja2==3.1.6\n"))
	if got != hex.EncodeToString(sum[:]) {
		t.Fatalf("%s", got)
	}
	dir := filepath.Join(t.TempDir(), "env")
	touch(t, VenvPython(dir))
	os.WriteFile(filepath.Join(dir, VenvMarkerName), []byte(`{"requirements_sha256":"`+got+`","python":"p","python_version":"3.13.1","created":"2026-12-06T10:00:00Z"}`), 0o644)
	if !VenvReady(dir, got) {
		t.Fatal("old marker not ready")
	}
	if mk, _ := ReadVenvMarker(dir); mk.Method != "" {
		t.Fatalf("%+v", mk)
	}
}

func TestPyprojectSHA256(t *testing.T) {
	a := PyprojectSHA256(Pyproject{Dependencies: []string{"a==1", "b==2"}, RequiresPython: ">=3.12"})
	sum := sha256.Sum256([]byte("pyproject\n>=3.12\na==1\nb==2\n"))
	if a != hex.EncodeToString(sum[:]) {
		t.Fatal(a)
	}
	if b := PyprojectSHA256(Pyproject{Dependencies: []string{"b==2", "a==1"}, RequiresPython: ">=3.12"}); b == a {
		t.Fatal("order ignored")
	}
}
