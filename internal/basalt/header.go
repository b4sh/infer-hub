// Package basalt is the runner's knowledge of the Basalt engine (§3.4): the .basalt model file
// header, the model scan and default profile. Launch, options and log parsing follow in 21.5-21.7.
package basalt

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"sync"
	"time"

	"infer-hub/internal/memopts"
)

// Header layout (Basalt tools/model_file.py): 64 KiB, little endian.
const (
	HeaderBytes = 64 << 10
	Version     = 2
	headerSize  = 64  // magic[8] u32 version, u32 sections, u64 file bytes, 40 reserved
	entrySize   = 128 // name[64] u64 offset, u64 size, sha256[32], 16 reserved
	maxMeta     = 256 << 20
)

// Magic starts every .basalt file.
var Magic = []byte("BASALTMF")

// Section is one named section of a .basalt file.
type Section struct {
	Name   string
	Offset uint64
	Size   uint64
}

// Header is what the runner reads from a .basalt file.
type Header struct {
	Version  uint32
	Sections []Section
	Name     string // meta "name": the model name the API reports
	Arch     string // meta gguf_kv["general.architecture"]: the Basalt family
	// MoE: true for a mixture-of-experts model, false for a dense one, nil when the meta does
	// not tell (§3.4, Stage 39).
	MoE *bool
	// Sampling: the model's sampling values by option name (§3.7).
	Sampling map[string]float64
	// CtxTrain is the training context, gguf_kv["<arch>.context_length"] (0 = not told).
	CtxTrain int
	// Drafter: the pack holds a drafter (an MTP head or a DFlash / DSpark block; Stage 41).
	Drafter bool
}

// ErrNotBasalt is returned for a file without the BASALTMF magic.
var ErrNotBasalt = errors.New("not a .basalt model file")

// ReadHeader reads the section table and the architecture and name from the meta section.
func ReadHeader(path string) (*Header, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	head := make([]byte, HeaderBytes)
	if _, err := io.ReadFull(f, head); err != nil {
		return nil, fmt.Errorf("%s: header: %w", path, err)
	}
	if !bytes.Equal(head[:8], Magic) {
		return nil, fmt.Errorf("%s: %w", path, ErrNotBasalt)
	}
	h := &Header{Version: binary.LittleEndian.Uint32(head[8:])}
	if h.Version != Version {
		return nil, fmt.Errorf("%s: .basalt version %d, the runner reads version %d", path, h.Version, Version)
	}
	n := binary.LittleEndian.Uint32(head[12:])
	if n > (HeaderBytes-headerSize)/entrySize {
		return nil, fmt.Errorf("%s: %d sections do not fit the header", path, n)
	}
	var meta *Section
	for i := uint32(0); i < n; i++ {
		e := head[headerSize+i*entrySize:]
		s := Section{Name: string(bytes.TrimRight(e[:64], "\x00")),
			Offset: binary.LittleEndian.Uint64(e[64:]), Size: binary.LittleEndian.Uint64(e[72:])}
		h.Sections = append(h.Sections, s)
		if s.Name == "meta" {
			meta = &h.Sections[len(h.Sections)-1]
		}
	}
	if meta == nil {
		return nil, fmt.Errorf("%s: no meta section", path)
	}
	if meta.Size > maxMeta {
		return nil, fmt.Errorf("%s: meta section of %d bytes", path, meta.Size)
	}
	buf := make([]byte, meta.Size)
	if _, err := f.ReadAt(buf, int64(meta.Offset)); err != nil {
		return nil, fmt.Errorf("%s: meta: %w", path, err)
	}
	var m struct {
		Name string                     `json:"name"`
		KV   map[string]json.RawMessage `json:"gguf_kv"`
	}
	if err := json.Unmarshal(buf, &m); err != nil {
		return nil, fmt.Errorf("%s: meta: %w", path, err)
	}
	h.Name = m.Name
	_ = json.Unmarshal(m.KV["general.architecture"], &h.Arch) // not a string = no architecture
	h.MoE = MoEOf(h.Arch, m.KV)
	h.Sampling = samplingOf(m.KV)
	if n, ok := memopts.JSONNumber(m.KV[h.Arch+".context_length"]); ok && n > 0 && n <= math.MaxInt32 {
		h.CtxTrain = int(n)
	}
	h.Drafter = drafterOf(h.Arch, m.KV, buf)
	return h, nil
}

// drafterKeys: the meta objects convert.py writes for a drafter, by kind (seen in packs of
// Qwen4, Muse Glimmer, Inkling 2 and Gemma 4).
var drafterKeys = []string{"drafter", "mtp", "dflash2", "dspark", "assistant"}

// drafterOf tells whether a pack holds a drafter: one of drafterKeys, or MTP layers in gguf_kv.
func drafterOf(arch string, kv map[string]json.RawMessage, meta []byte) bool {
	if n, ok := memopts.JSONNumber(kv[arch+".nextn_predict_layers"]); ok && n > 0 {
		return true
	}
	var top map[string]json.RawMessage
	if json.Unmarshal(meta, &top) != nil {
		return false
	}
	for _, k := range drafterKeys {
		if v, ok := top[k]; ok && string(v) != "null" && string(v) != "false" {
			return true
		}
	}
	return false
}

// CtxTrain is a .basalt model's training context (0 when unreadable or not told).
func CtxTrain(path string) int {
	if h, err := CachedHeader(path); err == nil {
		return h.CtxTrain
	}
	return 0
}

// HasDrafter is whether a .basalt file holds a drafter (false when unreadable).
func HasDrafter(path string) bool {
	h, err := CachedHeader(path)
	return err == nil && h.Drafter
}

// samplingKV: gguf_kv key -> option (GGUF_SAMPLING in Basalt's serve/engine/modelfile.py).
var samplingKV = map[string]string{"temp": "temperature", "top_p": "top-p", "top_k": "top-k", "min_p": "min-p",
	"penalty_repeat": "repetition-penalty", "penalty_last_n": "penalty-last-n"}

// samplingOf is the model's sampling values as Basalt takes them: a top_k of 0 is no value (§3.7).
func samplingOf(kv map[string]json.RawMessage) map[string]float64 {
	var out map[string]float64
	for from, key := range samplingKV {
		v, ok := memopts.JSONNumber(kv["general.sampling."+from])
		if !ok || (key == "top-k" && v == 0) {
			continue
		}
		if out == nil {
			out = map[string]float64{}
		}
		out[key] = memopts.Float32Value(v)
	}
	return out
}

// Sampling is the model's sampling values of a .basalt file (nil when it has none or cannot be
// read).
func Sampling(path string) map[string]float64 {
	if h, err := CachedHeader(path); err == nil {
		return h.Sampling
	}
	return nil
}

// MoEOf tells from a pack's gguf_kv whether the model is MoE (Stage 39): `<arch>.expert_count`
// > 0 = MoE; 0 or no key with an architecture = dense; no architecture, or a count that is not
// a whole number >= 0 = unknown (nil).
func MoEOf(arch string, kv map[string]json.RawMessage) *bool {
	if arch == "" {
		return nil
	}
	raw, ok := kv[arch+".expert_count"]
	if !ok {
		return boolPtr(false)
	}
	var n *float64 // nil for JSON null, which Unmarshal into a float64 would take as 0
	if err := json.Unmarshal(raw, &n); err != nil || n == nil || *n < 0 || *n != float64(int64(*n)) {
		return nil
	}
	return boolPtr(*n > 0)
}

func boolPtr(b bool) *bool { return &b }

// MoE is whether a .basalt file holds a MoE model (nil when unreadable or unknown).
func MoE(path string) *bool {
	if h, err := CachedHeader(path); err == nil {
		return h.MoE
	}
	return nil
}

type cacheKey struct {
	path  string
	size  int64
	mtime time.Time
}

type cacheVal struct {
	h   *Header
	err error
}

var cache sync.Map // cacheKey -> cacheVal

// CachedHeader is ReadHeader cached by path, size and mtime (meta is ~12 MB for Qwen4). The
// returned header is shared: do not modify it.
func CachedHeader(path string) (*Header, error) {
	st, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	if !st.Mode().IsRegular() {
		return nil, fmt.Errorf("%s: not a regular file", path)
	}
	k := cacheKey{path, st.Size(), st.ModTime()}
	if v, hit := cache.Load(k); hit {
		c := v.(cacheVal)
		return c.h, c.err
	}
	h, err := ReadHeader(path)
	cache.Store(k, cacheVal{h, err})
	return h, err
}

// Family is the architecture id of a .basalt file ("" when unreadable).
func Family(path string) string {
	if h, err := CachedHeader(path); err == nil {
		return h.Arch
	}
	return ""
}
