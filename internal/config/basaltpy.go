package config

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"
)

// Basalt Python environment (§3.5): which Python `basalt serve --python` gets, and the runner's
// own environments in <config>\basalt-venv\<req-hash>\.

// Where the Python of a Basalt start comes from.
const (
	PySourceSetting = "setting" // basaltPython
	PySourceInstall = "install" // <basalt top>\.venv
	PySourceRunner  = "runner"  // <config>\basalt-venv\<req-hash>
	PySourceNone    = ""        // no --python (no requirements to make an environment from)
)

// How a runner environment is made (§3.5).
const (
	PyMethodPipRequirements = "pip-requirements" // pip -r <top>\requirements.txt (Basalt up to 0.7.x)
	PyMethodPipPyproject    = "pip-pyproject"    // pip from pyproject.toml's [project].dependencies
	PyMethodUV              = "uv"               // uv sync from pyproject.toml + uv.lock
)

// VenvMarkerName is written last into a runner environment; without it the folder is not ready.
const VenvMarkerName = "basalt-venv.json"

// VenvTmpSuffix marks an environment being made.
const VenvTmpSuffix = ".tmp"

// VenvMarker is basalt-venv.json.
type VenvMarker struct {
	RequirementsSHA256 string    `json:"requirements_sha256"`
	Method             string    `json:"method,omitempty"` // PyMethod*; "" = pip-requirements
	Python             string    `json:"python"`           // the base interpreter it was made from
	PythonVersion      string    `json:"python_version"`   // e.g. "3.13.1"
	Created            time.Time `json:"created"`
}

// RequirementsSHA256 is the SHA-256 (hex) of a requirements file with CRLF / CR turned into LF.
func RequirementsSHA256(path string) (string, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return "", err
	}
	return sha256Hex(lf(b)), nil
}

// PyprojectSHA256 is the hash of a pip-pyproject environment's input (§3.5).
func PyprojectSHA256(pp Pyproject) string {
	var b strings.Builder
	b.WriteString("pyproject\n" + lfString(pp.RequiresPython) + "\n")
	for _, d := range pp.Dependencies {
		b.WriteString(lfString(d) + "\n")
	}
	return sha256Hex([]byte(b.String()))
}

// UVLockSHA256 is the hash of a uv environment's input: "uv.lock\n" + the file, LF-normalised.
func UVLockSHA256(path string) (string, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return "", err
	}
	return sha256Hex(append([]byte("uv.lock\n"), lf(b)...)), nil
}

func lf(b []byte) []byte {
	b = bytes.ReplaceAll(b, []byte("\r\n"), []byte("\n"))
	return bytes.ReplaceAll(b, []byte("\r"), []byte("\n"))
}

func lfString(s string) string { return string(lf([]byte(s))) }

func sha256Hex(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

// VenvHash is the folder name of an environment: the first 12 hex digits of the full SHA-256.
func VenvHash(sha string) string {
	if len(sha) > 12 {
		return sha[:12]
	}
	return sha
}

// BasaltVenvRoot is <config>\basalt-venv.
func (s *Store) BasaltVenvRoot() string { return filepath.Join(s.Dir, "basalt-venv") }

// BasaltVenvDir is the runner environment for requirements with this SHA-256.
func (s *Store) BasaltVenvDir(sha string) string {
	return filepath.Join(s.BasaltVenvRoot(), VenvHash(sha))
}

// VenvPython is an environment's interpreter.
func VenvPython(dir string) string { return filepath.Join(dir, "Scripts", "python.exe") }

// ReadVenvMarker reads dir's marker.
func ReadVenvMarker(dir string) (*VenvMarker, error) {
	var m VenvMarker
	ok, err := readJSON(filepath.Join(dir, VenvMarkerName), &m)
	if err != nil {
		return nil, err
	}
	if !ok {
		return nil, os.ErrNotExist
	}
	return &m, nil
}

// VenvReady tells whether dir is a finished environment for requirements with this SHA-256: not
// a .tmp folder, a marker naming the same SHA-256, and its interpreter present.
func VenvReady(dir, sha string) bool {
	if strings.HasSuffix(strings.ToLower(dir), VenvTmpSuffix) {
		return false
	}
	m, err := ReadVenvMarker(dir)
	if err != nil || !strings.EqualFold(m.RequirementsSHA256, sha) {
		return false
	}
	return isFile(VenvPython(dir))
}

// BasaltPy is the Python a Basalt start uses (§3.5).
type BasaltPy struct {
	Path   string `json:"path,omitempty"` // passed as --python ("" = none)
	Source string `json:"source"`         // PySource*
	// Runner environments: whether it is made, its folder, the requirements file it is for
	// (requirements.txt, pyproject.toml or uv.lock) and how it is made.
	Ready        bool   `json:"ready"`
	EnvDir       string `json:"envDir,omitempty"`
	Requirements string `json:"requirements,omitempty"`
	SHA256       string `json:"sha256,omitempty"`
	Method       string `json:"method,omitempty"` // PyMethod*
	// What making it needs: the Python 3 minor range (max exclusive, 0 = none), pyproject.toml's
	// requires-python (the full check of the base's version, PythonAllows), its dependencies
	// (pip-pyproject) and uv.exe (uv; "" when a ready uv environment is used without uv).
	MinMinor       int      `json:"minMinor,omitempty"`
	MaxMinor       int      `json:"maxMinor,omitempty"`
	RequiresPython string   `json:"-"`
	Dependencies   []string `json:"-"`
	UV             string   `json:"-"`
}

// lookUV is uv.exe from s.LookUV or PATH ("" when none).
func (s *Store) lookUV() string {
	if s.LookUV != nil {
		return s.LookUV()
	}
	p, err := exec.LookPath("uv.exe")
	if err != nil {
		return ""
	}
	return p
}

// ResolveBasaltPython picks the Python for st's Basalt install, first match wins: basaltPython;
// <top>\.venv\Scripts\python.exe when it exists; the runner environment for the install's
// requirements (Ready false when it still has to be made): requirements.txt (pip), else
// pyproject.toml with uv.lock and uv.exe found or the uv environment already made (uv), else pyproject.toml with a non-empty
// dependencies list (pip from it). With none of them the result is PySourceNone (Basalt finds its own Python). An
// unreadable or invalid file is an error naming it.
func (s *Store) ResolveBasaltPython(st Settings) (BasaltPy, error) {
	if st.BasaltPython != "" {
		return BasaltPy{Path: st.BasaltPython, Source: PySourceSetting, Ready: true}, nil
	}
	if st.BasaltExe == "" {
		return BasaltPy{Source: PySourceNone}, nil
	}
	if def := BasaltDefaultPython(st.BasaltExe); isFile(def) {
		return BasaltPy{Path: def, Source: PySourceInstall, Ready: true}, nil
	}
	top := BasaltTop(st.BasaltExe)
	runner := func(file, method, sha string, minor int) BasaltPy {
		dir := s.BasaltVenvDir(sha)
		return BasaltPy{Path: VenvPython(dir), Source: PySourceRunner, Ready: VenvReady(dir, sha), EnvDir: dir,
			Requirements: file, SHA256: sha, Method: method, MinMinor: minor}
	}
	req := filepath.Join(top, "requirements.txt")
	sha, err := RequirementsSHA256(req)
	if err == nil {
		return runner(req, PyMethodPipRequirements, sha, DefaultMinPythonMinor), nil
	} else if !errors.Is(err, os.ErrNotExist) {
		return BasaltPy{}, err
	}
	ppFile := filepath.Join(top, "pyproject.toml")
	pp, err := ReadPyproject(ppFile)
	if errors.Is(err, os.ErrNotExist) {
		return BasaltPy{Source: PySourceNone}, nil
	} else if err != nil {
		return BasaltPy{}, err
	}
	if err := PythonRangeError(pp.RequiresPython); err != nil {
		return BasaltPy{}, fmt.Errorf("%s: %w", ppFile, err)
	}
	minor, maxMinor := PythonRange(pp.RequiresPython)
	lock := filepath.Join(top, "uv.lock")
	if isFile(lock) {
		// a made uv environment needs no uv.exe to run: it stays in use when uv is gone from PATH
		sha, err := UVLockSHA256(lock)
		uv := s.lookUV()
		if err == nil && (uv != "" || VenvReady(s.BasaltVenvDir(sha), sha)) {
			r := runner(lock, PyMethodUV, sha, minor)
			r.MaxMinor, r.UV, r.RequiresPython = maxMinor, uv, pp.RequiresPython
			return r, nil
		} else if err != nil && uv != "" {
			return BasaltPy{}, err
		}
	}
	if len(pp.Dependencies) == 0 {
		// nothing for pip to install: an empty environment would only hide the missing packages
		return BasaltPy{Source: PySourceNone}, nil
	}
	r := runner(ppFile, PyMethodPipPyproject, PyprojectSHA256(pp), minor)
	r.MaxMinor, r.Dependencies, r.RequiresPython = maxMinor, pp.Dependencies, pp.RequiresPython
	return r, nil
}

// MarshalVenvMarker is the marker's file content.
func MarshalVenvMarker(m VenvMarker) []byte {
	b, _ := json.MarshalIndent(m, "", "  ")
	return append(b, '\n')
}
