package config

import (
	"os"
	"path/filepath"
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
