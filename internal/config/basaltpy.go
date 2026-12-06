package config

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"os"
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
	PySourceNone    = ""        // no --python (no requirements.txt to make an environment from)
)

// VenvMarkerName is written last into a runner environment; without it the folder is not ready.
const VenvMarkerName = "basalt-venv.json"

// VenvTmpSuffix marks an environment being made.
const VenvTmpSuffix = ".tmp"

// VenvMarker is basalt-venv.json.
type VenvMarker struct {
	RequirementsSHA256 string    `json:"requirements_sha256"`
	Python             string    `json:"python"`         // the base interpreter it was made from
	PythonVersion      string    `json:"python_version"` // e.g. "3.13.1"
	Created            time.Time `json:"created"`
}

// RequirementsSHA256 is the SHA-256 (hex) of a requirements file with CRLF / CR turned into LF.
func RequirementsSHA256(path string) (string, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return "", err
	}
	b = bytes.ReplaceAll(b, []byte("\r\n"), []byte("\n"))
	b = bytes.ReplaceAll(b, []byte("\r"), []byte("\n"))
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:]), nil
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
	// Runner environments: whether it is made, its folder and the requirements it is for.
	Ready        bool   `json:"ready"`
	EnvDir       string `json:"envDir,omitempty"`
	Requirements string `json:"requirements,omitempty"`
	SHA256       string `json:"sha256,omitempty"`
}

// ResolveBasaltPython picks the Python for st's Basalt install, first match wins: basaltPython;
// <top>\.venv\Scripts\python.exe when it exists; the runner environment for the install's
// requirements.txt (Ready false when it still has to be made). With no requirements.txt the
// result is PySourceNone (Basalt finds its own Python). An unreadable requirements.txt is an
// error.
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
	req := filepath.Join(BasaltTop(st.BasaltExe), "requirements.txt")
	sha, err := RequirementsSHA256(req)
	if errors.Is(err, os.ErrNotExist) {
		return BasaltPy{Source: PySourceNone}, nil
	} else if err != nil {
		return BasaltPy{}, err
	}
	dir := s.BasaltVenvDir(sha)
	return BasaltPy{Path: VenvPython(dir), Source: PySourceRunner, Ready: VenvReady(dir, sha), EnvDir: dir,
		Requirements: req, SHA256: sha}, nil
}

// MarshalVenvMarker is the marker's file content.
func MarshalVenvMarker(m VenvMarker) []byte {
	b, _ := json.MarshalIndent(m, "", "  ")
	return append(b, '\n')
}
