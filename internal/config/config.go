// Package config holds the app's settings and model profiles in the config directory
// (default %USERPROFILE%\.config\infer-hub): settings.json, profiles.json, launch/*.ini.
package config

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
)

// Schema is the current version of settings.json and profiles.json.
const Schema = 1

// AppDirName is the directory under %USERPROFILE%\.config.
const AppDirName = "infer-hub"

// ResolveDir returns the config directory: flagDir when set, else %USERPROFILE%\.config\infer-hub.
func ResolveDir(flagDir string) (string, error) {
	if flagDir != "" {
		return filepath.Abs(flagDir)
	}
	home := os.Getenv("USERPROFILE")
	if home == "" {
		h, err := os.UserHomeDir()
		if err != nil {
			return "", fmt.Errorf("cannot find the user profile directory: %w", err)
		}
		home = h
	}
	return filepath.Join(home, ".config", AppDirName), nil
}

// Settings is settings.json.
type Settings struct {
	Schema            int    `json:"schema"`
	NinferServe       string `json:"ninferServe"`
	ModelsDir         string `json:"modelsDir"`
	UIPort            int    `json:"uiPort"`
	ProxyPort         int    `json:"proxyPort"`
	ServerPort        int    `json:"serverPort"`
	StartupTimeoutSec int    `json:"startupTimeoutSec"`
	LastProfileID     string `json:"lastProfileId"`
	AutostartProxy    bool   `json:"autostartProxy"` // the proxy's on/off switch (§5)
	FailuresKeep      int    `json:"failuresKeep"`
	BasaltExe         string `json:"basaltExe"`      // basalt.exe (§3.4); "" = .basalt models cannot start
	BasaltPython      string `json:"basaltPython"`   // "" = BasaltDefaultPython when it exists
	OpenUIOnStart     bool   `json:"openUIOnStart"`  // open the UI in the browser when the app starts (§5)
	LlamaServerExe    string `json:"llamaServerExe"` // llama-server.exe (§3.8); "" = .gguf models cannot start
}

// LlamaServerExeName is the file name llamaServerExe must have.
const LlamaServerExeName = "llama-server.exe"

// BasaltExeName is the file name basaltExe must have.
const BasaltExeName = "basalt.exe"

// BasaltTop is the Basalt top directory (bin\..) of basalt.exe; Basalt runs with this cwd.
func BasaltTop(exe string) string { return filepath.Dir(filepath.Dir(exe)) }

// BasaltDefaultPython is the Python of a Basalt install: <top>\.venv\Scripts\python.exe.
func BasaltDefaultPython(exe string) string {
	return filepath.Join(BasaltTop(exe), ".venv", "Scripts", "python.exe")
}

// BasaltPythonPath is the Python passed to `basalt serve --python`: basaltPython when set, else
// the install's default when that file exists, else "" (no --python: Basalt finds its own).
func (s Settings) BasaltPythonPath() string {
	if s.BasaltPython != "" {
		return s.BasaltPython
	}
	if s.BasaltExe == "" {
		return ""
	}
	if def := BasaltDefaultPython(s.BasaltExe); isFile(def) {
		return def
	}
	return ""
}

func isFile(p string) bool {
	info, err := os.Stat(p)
	return err == nil && info.Mode().IsRegular()
}

// DefaultSettings returns the settings used for fields missing from settings.json.
func DefaultSettings() Settings {
	return Settings{
		Schema:            Schema,
		UIPort:            8090,
		ProxyPort:         8080,
		ServerPort:        8081,
		StartupTimeoutSec: 120,
		AutostartProxy:    true,
		FailuresKeep:      50,
		OpenUIOnStart:     true,
	}
}

// Validate checks value ranges (not whether the paths exist).
func (s Settings) Validate() error {
	var errs []string
	ports := map[string]int{"uiPort": s.UIPort, "proxyPort": s.ProxyPort, "serverPort": s.ServerPort}
	seen := map[int]string{}
	for _, name := range []string{"uiPort", "proxyPort", "serverPort"} {
		p := ports[name]
		if p < 1 || p > 65535 {
			errs = append(errs, name+" must be 1..65535")
		} else if other, ok := seen[p]; ok {
			errs = append(errs, fmt.Sprintf("%s and %s must differ", other, name))
		}
		seen[p] = name
	}
	if s.StartupTimeoutSec < 1 {
		errs = append(errs, "startupTimeoutSec must be >= 1")
	}
	if s.FailuresKeep < 0 {
		errs = append(errs, "failuresKeep must be >= 0")
	}
	if s.NinferServe != "" && !filepath.IsAbs(s.NinferServe) {
		errs = append(errs, "ninferServe must be an absolute path")
	}
	if s.ModelsDir != "" && !filepath.IsAbs(s.ModelsDir) {
		errs = append(errs, "modelsDir must be an absolute path")
	}
	if s.BasaltExe != "" {
		if !filepath.IsAbs(s.BasaltExe) {
			errs = append(errs, "basaltExe must be an absolute path")
		} else if !strings.EqualFold(filepath.Base(s.BasaltExe), BasaltExeName) {
			errs = append(errs, "basaltExe must name "+BasaltExeName)
		}
	}
	if s.BasaltPython != "" && !filepath.IsAbs(s.BasaltPython) {
		errs = append(errs, "basaltPython must be an absolute path")
	}
	if s.LlamaServerExe != "" {
		if !filepath.IsAbs(s.LlamaServerExe) {
			errs = append(errs, "llamaServerExe must be an absolute path")
		} else if !strings.EqualFold(filepath.Base(s.LlamaServerExe), LlamaServerExeName) {
			errs = append(errs, "llamaServerExe must name "+LlamaServerExeName)
		}
	}
	return joinErrs("invalid settings", errs)
}

// StepDown is the automatic context step-down on VRAM OOM.
type StepDown struct {
	Enabled bool `json:"enabled"`
	Step    int  `json:"step"`
	Min     int  `json:"min"`
}

// StrictTools controls the proxy's strict marking: all function tools, or only the named ones.
type StrictTools struct {
	Enabled bool     `json:"enabled"`
	Only    []string `json:"only"`
}

// Measured is what the tuner found for a profile.
type Measured struct {
	GPU                string  `json:"gpu"`
	VRAMTotalMiB       int     `json:"vramTotalMiB"`
	VRAMUsedBeforeMiB  int     `json:"vramUsedBeforeMiB,omitempty"`
	MaxContext         int     `json:"maxContext"`
	RecommendedContext int     `json:"recommendedContext,omitempty"`
	Probes             int     `json:"probes,omitempty"`
	FreeAfterStartMiB  int     `json:"freeAfterStartMiB"`
	DecodeTokS         float64 `json:"decodeTokS"`
	At                 string  `json:"at"`
	// Vision is the vision residency the tuner ran with ("" = vision off; SPEC §5.5).
	Vision string `json:"vision,omitempty"`
}

// Profile sources.
const (
	SourceDefault = "default"
	SourceUser    = "user"
	SourceTuner   = "tuner"
)

// Pricing is what a hosted provider would charge for a profile's model, in USD per 1M tokens
// (§3.2). It is used only for the usage cost estimate. CachedInPerMTok nil = cached prompt tokens
// are priced at InPerMTok.
type Pricing struct {
	InPerMTok       float64  `json:"inPerMTok"`
	CachedInPerMTok *float64 `json:"cachedInPerMTok,omitempty"`
	OutPerMTok      float64  `json:"outPerMTok"`
}

// Profile is one entry of profiles.json. Options hold ninfer option names without `--`; values
// are string, bool or number (json.Number after loading).
type Profile struct {
	ID              string         `json:"id"`
	Name            string         `json:"name"`
	Source          string         `json:"source"`
	Model           string         `json:"model"`
	Options         map[string]any `json:"options"`
	ContextStepDown StepDown       `json:"contextStepDown"`
	StrictTools     StrictTools    `json:"strictTools"`
	Measured        *Measured      `json:"measured"`
	Notes           string         `json:"notes"`
	// Favorite profiles are listed first. Changed only through SetFavorite (the app keeps the
	// stored value on profile saves), so a stale editor copy cannot undo a toggle.
	Favorite bool `json:"favorite,omitempty"`
	// Pricing is optional (nil = no cost estimate, §3.2).
	Pricing *Pricing `json:"pricing,omitempty"`
}

// NewProfile returns a profile with defaults for everything but id and model.
func NewProfile(id, model string) Profile {
	return Profile{
		ID:              id,
		Name:            id,
		Source:          SourceUser,
		Model:           model,
		Options:         map[string]any{},
		ContextStepDown: StepDown{Enabled: true, Step: 8192, Min: 16384},
		StrictTools:     StrictTools{Enabled: true, Only: []string{}},
	}
}

// UnmarshalJSON fills defaults for missing fields and keeps option numbers as json.Number.
func (p *Profile) UnmarshalJSON(b []byte) error {
	type plain Profile
	v := plain(NewProfile("", ""))
	v.Source = ""
	dec := json.NewDecoder(bytes.NewReader(b))
	dec.UseNumber()
	if err := dec.Decode(&v); err != nil {
		return err
	}
	if v.Name == "" {
		v.Name = v.ID
	}
	if v.Source == "" {
		v.Source = SourceUser
	}
	if v.Options == nil {
		v.Options = map[string]any{}
	}
	if v.StrictTools.Only == nil {
		v.StrictTools.Only = []string{}
	}
	*p = Profile(v)
	return nil
}

// IDPattern is the allowed profile id (also used as the launch file name).
var IDPattern = regexp.MustCompile(`^[a-z0-9][a-z0-9._-]{0,99}$`)

// Validate checks the profile's own fields; option values are checked by package launch.
func (p *Profile) Validate() error {
	var errs []string
	if !IDPattern.MatchString(p.ID) || strings.Contains(p.ID, "..") {
		errs = append(errs, "id must match "+IDPattern.String())
	}
	if strings.HasSuffix(p.ID, totalsStem) {
		// <id>.totals.json would be the counters file of the Basalt profile <id without .totals>
		errs = append(errs, "id must not end in "+totalsStem)
	}
	if strings.TrimSpace(p.Model) == "" {
		errs = append(errs, "model is required")
	}
	switch p.Source {
	case SourceDefault, SourceUser, SourceTuner:
	default:
		errs = append(errs, "source must be default, user or tuner")
	}
	if p.ContextStepDown.Step <= 0 {
		errs = append(errs, "contextStepDown.step must be > 0")
	}
	if p.ContextStepDown.Min <= 0 {
		errs = append(errs, "contextStepDown.min must be > 0")
	}
	for _, n := range p.StrictTools.Only {
		if strings.TrimSpace(n) == "" {
			errs = append(errs, "strictTools.only must not contain empty names")
			break
		}
	}
	if pr := p.Pricing; pr != nil {
		bad := func(v float64) bool { return v < 0 || math.IsNaN(v) || math.IsInf(v, 0) }
		if bad(pr.InPerMTok) || bad(pr.OutPerMTok) || (pr.CachedInPerMTok != nil && bad(*pr.CachedInPerMTok)) {
			errs = append(errs, "pricing values must be numbers >= 0")
		}
	}
	return joinErrs("invalid profile "+p.ID, errs)
}

// ModelPath resolves the profile's model against modelsDir (absolute paths are kept).
func (p *Profile) ModelPath(modelsDir string) string {
	if filepath.IsAbs(p.Model) {
		return filepath.Clean(p.Model)
	}
	return filepath.Join(modelsDir, p.Model)
}

// ErrNotFound is returned for an unknown profile id.
var ErrNotFound = errors.New("profile not found")

// Store reads and writes the config directory. Methods are safe for concurrent use.
type Store struct {
	Dir string
	// LookUV returns uv.exe for Basalt environments (§3.5), "" when there is none; nil = PATH.
	LookUV func() string
	mu     sync.Mutex
	kinds  []ModelKind // model file kinds of the engines; nil = ninfer only
}

// SetModelKinds sets the engines' model kinds the scan and default profiles use (package engine).
func (s *Store) SetModelKinds(kinds []ModelKind) {
	s.mu.Lock()
	s.kinds = append([]ModelKind(nil), kinds...)
	s.mu.Unlock()
}

func (s *Store) modelKinds() []ModelKind {
	if s.kinds == nil {
		return []ModelKind{NinferModels{}}
	}
	return s.kinds
}

// Open creates the config directory when missing.
func Open(dir string) (*Store, error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	return &Store{Dir: dir}, nil
}

func (s *Store) settingsPath() string { return filepath.Join(s.Dir, "settings.json") }
func (s *Store) profilesPath() string { return filepath.Join(s.Dir, "profiles.json") }

// LaunchDir is where launch files are written.
func (s *Store) LaunchDir() string { return filepath.Join(s.Dir, "launch") }

// LaunchPath is the ninfer launch file of a profile.
func (s *Store) LaunchPath(profileID string) string { return s.LaunchPathExt(profileID, ".ini") }

// LaunchPathExt is the launch file of a profile with the engine's extension (".ini", ".json").
func (s *Store) LaunchPathExt(profileID, ext string) string {
	return filepath.Join(s.LaunchDir(), profileID+ext)
}

// UsagePath is the token usage file (§3.2).
func (s *Store) UsagePath() string { return filepath.Join(s.Dir, "usage.json") }

// FailuresDir is where tool-failure records are stored.
func (s *Store) FailuresDir() string { return filepath.Join(s.Dir, "failures") }

// Settings loads settings.json; missing file or fields take defaults.
func (s *Store) Settings() (Settings, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.loadSettings()
}

func (s *Store) loadSettings() (Settings, error) {
	st := DefaultSettings()
	ok, err := readJSON(s.settingsPath(), &st)
	if err != nil || !ok {
		return st, err
	}
	if err := checkSchema("settings.json", &st.Schema); err != nil {
		return st, err
	}
	return st, nil
}

// SaveSettings validates and writes settings.json.
func (s *Store) SaveSettings(st Settings) error {
	st.Schema = Schema
	if err := st.Validate(); err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return writeJSON(s.settingsPath(), st)
}

// UpdateSettings loads, applies fn and saves.
func (s *Store) UpdateSettings(fn func(*Settings)) (Settings, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	st, err := s.loadSettings()
	if err != nil {
		return st, err
	}
	fn(&st)
	st.Schema = Schema
	if err := st.Validate(); err != nil {
		return st, err
	}
	return st, writeJSON(s.settingsPath(), st)
}

type profilesFile struct {
	Schema   int       `json:"schema"`
	Profiles []Profile `json:"profiles"`
}

// Profiles loads all profiles in file order.
func (s *Store) Profiles() ([]Profile, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.loadProfiles()
}

func (s *Store) loadProfiles() ([]Profile, error) {
	f := profilesFile{Schema: Schema}
	ok, err := readJSON(s.profilesPath(), &f)
	if err != nil {
		return nil, err
	}
	if ok {
		if err := checkSchema("profiles.json", &f.Schema); err != nil {
			return nil, err
		}
	}
	if f.Profiles == nil {
		f.Profiles = []Profile{}
	}
	return f.Profiles, nil
}

func (s *Store) writeProfiles(ps []Profile) error {
	return writeJSON(s.profilesPath(), profilesFile{Schema: Schema, Profiles: ps})
}

// Profile returns one profile or ErrNotFound.
func (s *Store) Profile(id string) (Profile, error) {
	ps, err := s.Profiles()
	if err != nil {
		return Profile{}, err
	}
	for _, p := range ps {
		if p.ID == id {
			return p, nil
		}
	}
	return Profile{}, fmt.Errorf("%w: %s", ErrNotFound, id)
}

// PutProfile validates and inserts or replaces (by id) a profile.
func (s *Store) PutProfile(p Profile) error {
	if p.Options == nil {
		p.Options = map[string]any{}
	}
	if p.StrictTools.Only == nil {
		p.StrictTools.Only = []string{}
	}
	if p.Name == "" {
		p.Name = p.ID
	}
	if err := p.Validate(); err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	ps, err := s.loadProfiles()
	if err != nil {
		return err
	}
	for i := range ps {
		if ps[i].ID == p.ID {
			ps[i] = p
			return s.writeProfiles(ps)
		}
	}
	return s.writeProfiles(append(ps, p))
}

// SetFavorite changes only the favorite flag of a profile (file order and other fields kept);
// ErrNotFound when it does not exist.
func (s *Store) SetFavorite(id string, fav bool) (Profile, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	ps, err := s.loadProfiles()
	if err != nil {
		return Profile{}, err
	}
	for i := range ps {
		if ps[i].ID == id {
			ps[i].Favorite = fav
			return ps[i], s.writeProfiles(ps)
		}
	}
	return Profile{}, fmt.Errorf("%w: %s", ErrNotFound, id)
}

// DeleteProfile removes a profile and its launch files (§3); ErrNotFound when it does not exist.
func (s *Store) DeleteProfile(id string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	ps, err := s.loadProfiles()
	if err != nil {
		return err
	}
	for i := range ps {
		if ps[i].ID == id {
			if err := s.writeProfiles(append(ps[:i], ps[i+1:]...)); err != nil {
				return err
			}
			s.removeLaunchFiles(id)
			return nil
		}
	}
	return fmt.Errorf("%w: %s", ErrNotFound, id)
}

// readJSON decodes file into v; returns false (and no error) when the file does not exist.
func readJSON(file string, v any) (bool, error) {
	b, err := os.ReadFile(file)
	if errors.Is(err, os.ErrNotExist) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	b = bytes.TrimPrefix(b, []byte("\xef\xbb\xbf"))
	if err := json.Unmarshal(b, v); err != nil {
		return false, fmt.Errorf("%s is not valid: %w", filepath.Base(file), err)
	}
	return true, nil
}

// checkSchema treats a missing schema as the current one and rejects newer ones.
func checkSchema(name string, schema *int) error {
	if *schema == 0 {
		*schema = Schema
	}
	if *schema > Schema {
		return fmt.Errorf("%s has schema %d, newer than supported %d", name, *schema, Schema)
	}
	return nil
}

func writeJSON(file string, v any) error {
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	return WriteFileAtomic(file, append(b, '\n'))
}

// WriteFileAtomic writes to a temp file in the same directory and renames it over file.
func WriteFileAtomic(file string, data []byte) error {
	dir := filepath.Dir(file)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(dir, filepath.Base(file)+".*.tmp")
	if err != nil {
		return err
	}
	name := tmp.Name()
	_, werr := tmp.Write(data)
	if serr := tmp.Sync(); werr == nil {
		werr = serr
	}
	if cerr := tmp.Close(); werr == nil {
		werr = cerr
	}
	if werr == nil {
		werr = os.Rename(name, file)
	}
	if werr != nil {
		os.Remove(name)
	}
	return werr
}

func joinErrs(prefix string, errs []string) error {
	if len(errs) == 0 {
		return nil
	}
	return fmt.Errorf("%s: %s", prefix, strings.Join(errs, "; "))
}
