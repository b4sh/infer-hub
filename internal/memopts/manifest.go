package memopts

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"sync"
	"time"
)

// .ninfer header (format version 3, §7 Stage 19): magic "NINFER\0", 1-byte format version,
// u64 LE length of the manifest area, 16-byte id, then the manifest JSON (padded with blanks
// up to the data that follows).
const (
	headerSize      = 32
	maxManifestSize = 16 << 20
)

var magic = []byte("NINFER\x00")

// Manifest is the part of a .ninfer manifest the runner reads.
type Manifest struct {
	Version    int
	Components map[string]ManifestComponent
	// TableBound: the file binds its n-gram table (`bindings` has `ngram/table`), i.e. a table
	// file, or a model published with its table (Stage 20, §3.3).
	TableBound bool
}

// ManifestComponent is one component (text, vision, dspark, ngram, ...) of a model file.
type ManifestComponent struct {
	ModelType     string   `json:"model_type"`
	Architectures []string `json:"architectures"`
	// n-gram shape (ngram component; §3.3)
	VocabSize     int `json:"vocab_size"`
	NgramSize     int `json:"ngram_size"`
	HeadsPerNgram int `json:"heads_per_ngram"`
}

// TextModelType is the model_type of the text component ("" when there is none).
func (m *Manifest) TextModelType() string { return m.Components["text"].ModelType }

func (m *Manifest) has(c string) bool { _, ok := m.Components[c]; return ok }

// IsModel: the file has a text component (a table file has none).
func (m *Manifest) IsModel() bool { return m.has("text") }

// IsNgramTable: an n-gram table file (an ngram component and no text).
func (m *Manifest) IsNgramTable() bool { return m.has("ngram") && !m.has("text") }

// NeedsTable: a model with an n-gram component whose table is stored separately, so ninfer
// needs --ngram-table (§8, Stage 20.1).
func (m *Manifest) NeedsTable() bool { return m.IsModel() && m.has("ngram") && !m.TableBound }

// TableMatches reports whether table (an n-gram table file) has the n-gram shape of model m.
func (m *Manifest) TableMatches(table *Manifest) bool {
	if !m.has("ngram") || table == nil || !table.IsNgramTable() {
		return false
	}
	a, b := m.Components["ngram"], table.Components["ngram"]
	return a.VocabSize > 0 && a.VocabSize == b.VocabSize && a.NgramSize == b.NgramSize && a.HeadsPerNgram == b.HeadsPerNgram
}

// ReadManifest reads the manifest of a .ninfer file without reading the weights.
func ReadManifest(path string) (*Manifest, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var h [headerSize]byte
	if _, err := io.ReadFull(f, h[:]); err != nil {
		return nil, fmt.Errorf("%s: short header: %w", path, err)
	}
	if !bytes.Equal(h[:len(magic)], magic) {
		return nil, fmt.Errorf("%s: not a .ninfer file", path)
	}
	n := binary.LittleEndian.Uint64(h[8:16])
	if n == 0 || n > maxManifestSize {
		return nil, fmt.Errorf("%s: manifest length %d out of range", path, n)
	}
	buf := make([]byte, n)
	if _, err := io.ReadFull(f, buf); err != nil {
		return nil, fmt.Errorf("%s: truncated manifest: %w", path, err)
	}
	var raw struct {
		Components map[string]struct {
			Config ManifestComponent `json:"config"`
		} `json:"components"`
		Bindings map[string]json.RawMessage `json:"bindings"`
	}
	if err := json.NewDecoder(bytes.NewReader(buf)).Decode(&raw); err != nil { // ignores the padding
		return nil, fmt.Errorf("%s: manifest: %w", path, err)
	}
	_, bound := raw.Bindings["ngram/table"]
	m := &Manifest{Version: int(h[7]), Components: map[string]ManifestComponent{}, TableBound: bound}
	for k, c := range raw.Components {
		m.Components[k] = c.Config
	}
	return m, nil
}

// familyOfModelType maps a text model_type to a family ("" = unknown).
func familyOfModelType(t string) string {
	switch t {
	case "inkling2":
		return FamilyInkling2
	case "qwen3_5_text":
		return FamilyQwen35Core
	case "qwen4_exp_text":
		return FamilyFlashNext
	}
	return FamilyNone
}

var errUnknownType = errors.New("unknown model type")

// ReadManifestFamily is the family a model file's manifest names.
func ReadManifestFamily(path string) (string, error) {
	return manifestFamilyOf(ReadManifest(path))
}

func manifestFamilyOf(m *Manifest, err error) (string, error) {
	if err != nil {
		return FamilyNone, err
	}
	if fam := familyOfModelType(m.TextModelType()); fam != FamilyNone {
		return fam, nil
	}
	return FamilyNone, fmt.Errorf("%w %q", errUnknownType, m.TextModelType())
}

type cacheKey struct {
	path  string
	size  int64
	mtime time.Time
}

type cacheVal struct {
	m   *Manifest
	err error
}

var manCache sync.Map // cacheKey -> cacheVal

// CachedManifest is ReadManifest cached by path, size and mtime (a model's manifest can be
// several MiB). The returned manifest is shared: do not modify it.
func CachedManifest(path string) (*Manifest, error) {
	st, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	if !st.Mode().IsRegular() {
		return nil, fmt.Errorf("%s: not a regular file", path)
	}
	k := cacheKey{path, st.Size(), st.ModTime()}
	if v, hit := manCache.Load(k); hit {
		c := v.(cacheVal)
		return c.m, c.err
	}
	m, err := ReadManifest(path)
	manCache.Store(k, cacheVal{m, err})
	return m, err
}

// manifestFamily is the manifest's family, cached; ok = false when the file is missing,
// unreadable or of an unknown type.
func manifestFamily(path string) (string, bool) {
	fam, err := manifestFamilyOf(CachedManifest(path))
	return fam, err == nil
}
