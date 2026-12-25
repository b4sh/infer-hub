package memopts

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"strings"
	"sync"
	"time"
)

// .ninfer header: magic "NINFER\0", 1-byte format version, u64 LE length of the manifest area,
// 16-byte id, then the area. Version 3 (§7 Stage 19): the manifest JSON, padded with blanks up to
// the data that follows. Version 4 (Stage 42): binary sections, see manifest4.go.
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
	// Sampling: the values of the model's generation_config.json by option name (§3.7).
	Sampling map[string]float64
}

// ManifestComponent is one component (text, vision, dspark, ngram, ...) of a model file.
type ManifestComponent struct {
	ModelType     string   `json:"model_type"`
	Architectures []string `json:"architectures"`
	// n-gram shape (ngram component; §3.3)
	VocabSize     int `json:"vocab_size"`
	NgramSize     int `json:"ngram_size"`
	HeadsPerNgram int `json:"heads_per_ngram"`
	// MoE of the text component (Stage 39, rule at MoEOfConfig); nil = unknown.
	MoE *bool `json:"-"`
}

// MoE is whether the model is MoE, from its text component (nil = unknown or no text).
func (m *Manifest) MoE() *bool { return m.Components["text"].MoE }

// expertCountKeys are the config keys that hold the number of routed experts (Hugging Face
// names: Qwen num_experts, Mixtral num_local_experts, DeepSeek n_routed_experts).
var expertCountKeys = []string{"num_experts", "num_local_experts", "n_routed_experts"}

// MoEOfConfig tells from a text component's config whether the model is MoE (Stage 39; the
// local qwen3_5_text files are dense: no expert key, intermediate_size set):
//   - any expert count key > 0 = MoE;
//   - else a count key that is not a whole number >= 0 (null included) = unknown;
//   - else a count key (all 0) = dense;
//   - else model_type or an architecture containing "moe" = MoE;
//   - else any other key naming experts ("expert" or "moe" in it) = unknown;
//   - else intermediate_size > 0 (a dense feed-forward width) = dense;
//   - else unknown (nil).
func MoEOfConfig(cfg map[string]json.RawMessage) *bool {
	counted, bad := false, false
	for _, k := range expertCountKeys {
		raw, ok := cfg[k]
		if !ok {
			continue
		}
		var n *float64 // nil for JSON null
		if err := json.Unmarshal(raw, &n); err != nil || n == nil || *n < 0 || *n != float64(int64(*n)) {
			bad = true
			continue
		}
		if *n > 0 {
			return boolPtr(true)
		}
		counted = true
	}
	if bad {
		return nil
	}
	if counted {
		return boolPtr(false)
	}
	var typ string
	var archs []string
	_ = json.Unmarshal(cfg["model_type"], &typ)
	_ = json.Unmarshal(cfg["architectures"], &archs)
	for _, s := range append(archs, typ) {
		if strings.Contains(strings.ToLower(s), "moe") {
			return boolPtr(true)
		}
	}
	for k := range cfg {
		if l := strings.ToLower(k); strings.Contains(l, "expert") || strings.Contains(l, "moe") {
			return nil
		}
	}
	var ffn float64
	if json.Unmarshal(cfg["intermediate_size"], &ffn) == nil && ffn > 0 {
		return boolPtr(false)
	}
	return nil
}

func boolPtr(b bool) *bool { return &b }

// TextModelType is the model_type of the text component ("" when there is none).
func (m *Manifest) TextModelType() string { return m.Components["text"].ModelType }

func (m *Manifest) has(c string) bool { _, ok := m.Components[c]; return ok }

// IsModel: the file has a text component (a table file has none).
func (m *Manifest) IsModel() bool { return m.has("text") }

// IsNgramTable: an n-gram table file (an ngram component and no text).
func (m *Manifest) IsNgramTable() bool { return m.has("ngram") && !m.has("text") }

// NeedsTable: a model with an n-gram component whose table is stored separately, so ninfer
// needs --ngram-table (§8, Stage 20.1). Always false for format version 4: how it tells a bound
// table is not known (Stage 42.2).
func (m *Manifest) NeedsTable() bool {
	return m.Version != 4 && m.IsModel() && m.has("ngram") && !m.TableBound
}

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
	text := buf
	var v4 *area4
	switch h[7] {
	case 3:
	case 4:
		if v4, err = readArea4(buf); err != nil {
			return nil, fmt.Errorf("%s: %w", path, err)
		}
		text = v4.manifest
	default:
		return nil, fmt.Errorf("%s: .ninfer format version %d is not supported", path, h[7])
	}
	var raw struct {
		Components map[string]struct {
			Config json.RawMessage `json:"config"`
		} `json:"components"`
		Bindings map[string]json.RawMessage `json:"bindings"`
		Objects  json.RawMessage            `json:"objects"`
	}
	if err := json.NewDecoder(bytes.NewReader(text)).Decode(&raw); err != nil { // ignores the padding
		return nil, fmt.Errorf("%s: manifest: %w", path, err)
	}
	_, bound := raw.Bindings["ngram/table"]
	m := &Manifest{Version: int(h[7]), Components: map[string]ManifestComponent{}, TableBound: bound}
	for k, c := range raw.Components {
		var mc ManifestComponent
		var cfg map[string]json.RawMessage
		if len(c.Config) > 0 {
			if err := json.Unmarshal(c.Config, &mc); err != nil {
				return nil, fmt.Errorf("%s: manifest: %s config: %w", path, k, err)
			}
			if json.Unmarshal(c.Config, &cfg) == nil && k == "text" {
				mc.MoE = MoEOfConfig(cfg)
			}
		}
		m.Components[k] = mc
	}
	if st, err := f.Stat(); err == nil {
		if end := headerSize + int64(n); v4 != nil {
			off, size := v4.object(generationConfig)
			m.Sampling = readGenerationConfig(f, off, size, align4(end), st.Size())
		} else {
			m.Sampling = readSampling(f, raw.Objects, end, st.Size())
		}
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
	case "muse_glimmer":
		return FamilyMuseGlimmer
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

// MoE is whether a .ninfer file holds a MoE model (nil when unreadable or unknown).
func MoE(path string) *bool {
	if m, err := CachedManifest(path); err == nil {
		return m.MoE()
	}
	return nil
}

// manifestFamily is the manifest's family, cached; ok = false when the file is missing,
// unreadable or of an unknown type.
func manifestFamily(path string) (string, bool) {
	fam, err := manifestFamilyOf(CachedManifest(path))
	return fam, err == nil
}
