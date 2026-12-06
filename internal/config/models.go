package config

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"

	"infer-hub/internal/memopts"
)

// ModelExt is the extension of ninfer model files.
const ModelExt = ".ninfer"

// ModelKind is one engine's model files: what the scan and the default profiles need. Package
// engine implements it per engine; config cannot import engine (engine uses config).
type ModelKind interface {
	ModelExt() string
	// ScanDir lists the engine's models (and side files such as n-gram tables) in dir.
	ScanDir(dir string) (models, tables []Model, err error)
	// ApplyDefaults makes p (from DefaultProfile) the engine's default profile for its model
	// (§3, §3.4): options, step-down.
	ApplyDefaults(p *Profile, modelsDir string, tables []Model)
}

// NinferModels is ninfer's ModelKind: *.ninfer files, n-gram tables (§3.3).
type NinferModels struct{}

func (NinferModels) ModelExt() string { return ModelExt }

func (NinferModels) ScanDir(dir string) (models, tables []Model, err error) { return ScanModelDir(dir) }

// ApplyDefaults: DefaultProfile's options (max-context 16384, spec none); the only matching
// n-gram table; the Qwen4 / Flash-Next defaults (FlashNextDefaults).
func (NinferModels) ApplyDefaults(p *Profile, modelsDir string, tables []Model) {
	if t := defaultTable(modelsDir, p.Model, tables); t != "" {
		p.Options["ngram-table"] = t
	}
	if memopts.Family(filepath.Join(modelsDir, p.Model)) == memopts.FamilyFlashNext {
		for k, v := range FlashNextDefaults {
			p.Options[k] = v
		}
	}
}

// ScanKinds scans dir with every kind: models and tables of all kinds, each sorted by name.
func ScanKinds(dir string, kinds []ModelKind) (models, tables []Model, err error) {
	models, tables = []Model{}, []Model{}
	for _, k := range kinds {
		m, t, err := k.ScanDir(dir)
		if err != nil {
			return nil, nil, err
		}
		models, tables = append(models, m...), append(tables, t...)
	}
	sortModels(models)
	sortModels(tables)
	return models, tables, nil
}

func sortModels(l []Model) {
	sort.Slice(l, func(i, j int) bool { return strings.ToLower(l[i].File) < strings.ToLower(l[j].File) })
}

// kindOf is the kind whose extension modelFile has (nil when none).
func kindOf(kinds []ModelKind, modelFile string) ModelKind {
	for _, k := range kinds {
		if strings.EqualFold(filepath.Ext(modelFile), k.ModelExt()) {
			return k
		}
	}
	return nil
}

// Model is one model file found in the models directory.
type Model struct {
	File    string    `json:"file"` // base name, relative to the models dir
	Size    int64     `json:"size"`
	ModTime time.Time `json:"modTime"`
}

// ScanModels lists the model files in dir (ScanModelDir without the n-gram tables).
func ScanModels(dir string) ([]Model, error) {
	models, _, err := ScanModelDir(dir)
	return models, err
}

// ScanModelDir lists *.ninfer regular files in dir (non-recursive), sorted by name, split into
// models and n-gram tables (§3.3): a file whose manifest has no text component is not a model;
// one with an ngram component is a table, others are dropped. A file whose manifest cannot be
// read stays a model.
func ScanModelDir(dir string) (models, tables []Model, err error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, nil, err
	}
	models, tables = []Model{}, []Model{}
	for _, e := range entries {
		if !strings.EqualFold(filepath.Ext(e.Name()), ModelExt) {
			continue
		}
		info, err := e.Info()
		if err != nil || !info.Mode().IsRegular() {
			continue
		}
		m := Model{File: e.Name(), Size: info.Size(), ModTime: info.ModTime()}
		man, err := memopts.CachedManifest(filepath.Join(dir, e.Name()))
		switch {
		case err != nil || man.IsModel():
			models = append(models, m)
		case man.IsNgramTable():
			tables = append(tables, m)
		}
	}
	sortModels(models)
	sortModels(tables)
	return models, tables, nil
}

// MatchingTables returns the files of the tables (in dir) whose n-gram shape matches the model
// at modelPath (§3.3); none when the model's manifest cannot be read.
func MatchingTables(dir, modelPath string, tables []Model) []string {
	out := []string{}
	m, err := memopts.CachedManifest(modelPath)
	if err != nil {
		return out
	}
	for _, t := range tables {
		if tm, err := memopts.CachedManifest(filepath.Join(dir, t.File)); err == nil && m.TableMatches(tm) {
			out = append(out, t.File)
		}
	}
	return out
}

// defaultTable is the ngram-table of a new default profile: the only matching table when the
// model stores its table separately, else "".
func defaultTable(dir, modelFile string, tables []Model) string {
	path := filepath.Join(dir, modelFile)
	if m, err := memopts.CachedManifest(path); err != nil || !m.NeedsTable() {
		return ""
	}
	if match := MatchingTables(dir, path, tables); len(match) == 1 {
		return match[0]
	}
	return ""
}

// Slug turns a name into a profile id fragment: lower case, [a-z0-9._-], starting alphanumeric.
func Slug(s string) string {
	var b strings.Builder
	dash := false
	for _, r := range strings.ToLower(s) {
		ok := r >= 'a' && r <= 'z' || r >= '0' && r <= '9' || r == '.' || r == '_' || r == '-'
		if !ok {
			r = '-'
		}
		if r == '-' {
			if dash {
				continue
			}
			dash = true
		} else {
			dash = false
		}
		b.WriteRune(r)
	}
	out := strings.TrimLeft(b.String(), "-._")
	out = strings.TrimRight(out, "-.")
	for strings.Contains(out, "..") {
		out = strings.ReplaceAll(out, "..", ".")
	}
	if len(out) > 80 {
		out = strings.TrimRight(out[:80], "-.")
	}
	if out == "" {
		out = "model"
	}
	return out
}

// FlashNextDefaults are the options a new Qwen4 / Flash-Next default profile gets: the fastest
// lossless set of the speed check (§8, Stage 20.5): MTP drafting one token, CUDA Graphs for the
// host experts (~101 tok/s decode against ~86 with ninfer's defaults on an RTX 5070 Ti). The
// experts live in host RAM (as in every measured set): the 19-22 GB Qwen4 weights do not fit
// on a 16 GB GPU with ninfer's default `device` (Stage 20.6).
var FlashNextDefaults = map[string]any{"spec": "mtp", "draft-tokens": json.Number("1"), "cuda-graph": true, "expert-residency": "host"}

// DefaultProfile is the profile created for a model no profile refers to.
func DefaultProfile(id, modelFile string) Profile {
	p := NewProfile(id, modelFile)
	p.Name = strings.TrimSuffix(filepath.Base(modelFile), filepath.Ext(modelFile))
	p.Source = SourceDefault
	p.Options = map[string]any{"max-context": json.Number("16384"), "spec": "none"}
	return p
}

// samePath compares two paths the Windows way (case-insensitive, cleaned).
func samePath(a, b string) bool {
	return strings.EqualFold(filepath.Clean(a), filepath.Clean(b))
}

// ProfilesForModel returns the ids of profiles whose model resolves to modelFile in modelsDir.
func ProfilesForModel(ps []Profile, modelsDir, modelFile string) []string {
	want := filepath.Join(modelsDir, modelFile)
	ids := []string{}
	for i := range ps {
		if samePath(ps[i].ModelPath(modelsDir), want) {
			ids = append(ids, ps[i].ID)
		}
	}
	return ids
}

// ModelExists reports whether the profile's model file exists.
func (p *Profile) ModelExists(modelsDir string) bool {
	info, err := os.Stat(p.ModelPath(modelsDir))
	return err == nil && info.Mode().IsRegular()
}

// EnsureDefaultProfiles scans modelsDir and adds a default profile for every model that no
// profile refers to. Returns the scanned models and the ids of the created profiles.
func (s *Store) EnsureDefaultProfiles(modelsDir string) ([]Model, []string, error) {
	if modelsDir == "" {
		return nil, nil, fmt.Errorf("models directory is not set")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	kinds := s.modelKinds()
	models, tables, err := ScanKinds(modelsDir, kinds)
	if err != nil {
		return nil, nil, err
	}
	ps, err := s.loadProfiles()
	if err != nil {
		return nil, nil, err
	}
	ids := map[string]bool{}
	for _, p := range ps {
		ids[p.ID] = true
	}
	created := []string{}
	for _, m := range models {
		if len(ProfilesForModel(ps, modelsDir, m.File)) > 0 {
			continue
		}
		base := Slug(strings.TrimSuffix(filepath.Base(m.File), filepath.Ext(m.File))) + "-default"
		id := base
		for n := 2; ids[id]; n++ {
			id = base + "-" + strconv.Itoa(n)
		}
		ids[id] = true
		p := DefaultProfile(id, m.File)
		if k := kindOf(kinds, m.File); k != nil {
			k.ApplyDefaults(&p, modelsDir, tables)
		}
		ps = append(ps, p)
		created = append(created, id)
	}
	if len(created) > 0 {
		if err := s.writeProfiles(ps); err != nil {
			return nil, nil, err
		}
	}
	return models, created, nil
}
