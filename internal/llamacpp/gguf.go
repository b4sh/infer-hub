// Package llamacpp is the runner's knowledge of the llama.cpp engine (§3.8): the GGUF header,
// the model scan with sidecars, the launch argv, the option catalog and log parsing.
package llamacpp

import (
	"bufio"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"sync"
	"time"

	"infer-hub/internal/memopts"
)

// GGUF metadata value types (ggml/include/gguf.h).
const (
	typeUint8 = iota
	typeInt8
	typeUint16
	typeInt16
	typeUint32
	typeInt32
	typeFloat32
	typeBool
	typeString
	typeArray
	typeUint64
	typeInt64
	typeFloat64
)

var typeSize = map[uint32]int64{typeUint8: 1, typeInt8: 1, typeUint16: 2, typeInt16: 2,
	typeUint32: 4, typeInt32: 4, typeFloat32: 4, typeBool: 1, typeUint64: 8, typeInt64: 8, typeFloat64: 8}

const (
	maxString = 16 << 20 // a key or a kept string value; longer is a broken file
	keepStr   = 4 << 10  // longer string values are skipped, not kept
	maxKV     = 1 << 20
)

// Magic starts every GGUF file.
const Magic = "GGUF"

// ErrNotGGUF is returned for a file without the GGUF magic.
var ErrNotGGUF = errors.New("not a GGUF file")

// Header is what the runner reads from a GGUF file: its metadata up to the tensor table.
type Header struct {
	Version uint32
	Arch    string // general.architecture
	Name    string // general.name
	// KV holds the scalar metadata (uint64, int64, float64, bool, string up to 4 KiB); arrays
	// and longer strings are skipped.
	KV map[string]any
	// Skipped holds the keys whose values were skipped (arrays, longer strings): present in
	// the file but not in KV.
	Skipped map[string]bool
}

// Int is a numeric KV value as int64 (false when missing or not an integer).
func (h *Header) Int(key string) (int64, bool) {
	switch v := h.KV[key].(type) {
	case uint64:
		if v > math.MaxInt64 {
			return 0, false
		}
		return int64(v), true
	case int64:
		return v, true
	}
	return 0, false
}

// reader reads sequentially through a buffer and skips long runs by seeking.
type reader struct {
	f    *os.File
	br   *bufio.Reader
	pos  int64
	size int64
}

func (r *reader) read(b []byte) error {
	if r.pos+int64(len(b)) > r.size {
		return io.ErrUnexpectedEOF
	}
	n, err := io.ReadFull(r.br, b)
	r.pos += int64(n)
	if err == io.EOF {
		err = io.ErrUnexpectedEOF
	}
	return err
}

func (r *reader) skip(n int64) error {
	if n < 0 || n > r.size-r.pos {
		return io.ErrUnexpectedEOF
	}
	if n <= int64(r.br.Buffered()) {
		r.br.Discard(int(n))
		r.pos += n
		return nil
	}
	r.pos += n
	if _, err := r.f.Seek(r.pos, io.SeekStart); err != nil {
		return err
	}
	r.br.Reset(r.f)
	return nil
}

func (r *reader) u32() (uint32, error) {
	var b [4]byte
	err := r.read(b[:])
	return binary.LittleEndian.Uint32(b[:]), err
}

func (r *reader) u64() (uint64, error) {
	var b [8]byte
	err := r.read(b[:])
	return binary.LittleEndian.Uint64(b[:]), err
}

// str reads a string; keep = false skips it (any length).
func (r *reader) str(keep bool, limit uint64) (string, bool, error) {
	n, err := r.u64()
	if err != nil {
		return "", false, err
	}
	if !keep || n > limit {
		if keep && n > maxString {
			return "", false, fmt.Errorf("string of %d bytes", n)
		}
		if n > uint64(r.size) {
			return "", false, io.ErrUnexpectedEOF
		}
		return "", false, r.skip(int64(n))
	}
	b := make([]byte, n)
	if err := r.read(b); err != nil {
		return "", false, err
	}
	return string(b), true, nil
}

// maxArrayDepth bounds arrays of arrays (the GGUF spec allows them; none seen in real files).
const maxArrayDepth = 8

// skipArray skips an array's element type, count and elements, arrays of arrays included.
func (r *reader) skipArray(depth int) error {
	if depth >= maxArrayDepth {
		return fmt.Errorf("arrays nested more than %d deep", maxArrayDepth)
	}
	et, err := r.u32()
	if err != nil {
		return err
	}
	n, err := r.u64()
	if err != nil {
		return err
	}
	switch et {
	case typeString:
		if n > uint64(r.size)/8 { // each string has an 8-byte length
			return io.ErrUnexpectedEOF
		}
		for i := uint64(0); i < n; i++ {
			if _, _, err := r.str(false, 0); err != nil {
				return err
			}
		}
		return nil
	case typeArray:
		if n > uint64(r.size)/12 { // each array has a 4-byte type and an 8-byte count
			return io.ErrUnexpectedEOF
		}
		for i := uint64(0); i < n; i++ {
			if err := r.skipArray(depth + 1); err != nil {
				return err
			}
		}
		return nil
	}
	sz, ok := typeSize[et]
	if !ok {
		return fmt.Errorf("array of unknown type %d", et)
	}
	if n > uint64(r.size)/uint64(sz) {
		return io.ErrUnexpectedEOF
	}
	return r.skip(int64(n) * sz)
}

// value reads one value of type t; nil for a skipped one.
func (r *reader) value(t uint32) (any, error) {
	switch t {
	case typeString:
		s, kept, err := r.str(true, keepStr)
		if err != nil || !kept {
			return nil, err
		}
		return s, nil
	case typeArray:
		return nil, r.skipArray(0)
	}
	sz, ok := typeSize[t]
	if !ok {
		return nil, fmt.Errorf("unknown value type %d", t)
	}
	var b [8]byte
	if err := r.read(b[:sz]); err != nil {
		return nil, err
	}
	le := binary.LittleEndian
	switch t {
	case typeUint8:
		return uint64(b[0]), nil
	case typeInt8:
		return int64(int8(b[0])), nil
	case typeUint16:
		return uint64(le.Uint16(b[:])), nil
	case typeInt16:
		return int64(int16(le.Uint16(b[:]))), nil
	case typeUint32:
		return uint64(le.Uint32(b[:])), nil
	case typeInt32:
		return int64(int32(le.Uint32(b[:]))), nil
	case typeFloat32:
		return float64(math.Float32frombits(le.Uint32(b[:]))), nil
	case typeBool:
		return b[0] != 0, nil
	case typeUint64:
		return le.Uint64(b[:]), nil
	case typeInt64:
		return int64(le.Uint64(b[:])), nil
	default: // typeFloat64
		return math.Float64frombits(le.Uint64(b[:])), nil
	}
}

// ReadHeader reads the metadata of a GGUF file (versions 2 and 3) and stops before the tensor
// table.
func ReadHeader(path string) (*Header, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return nil, err
	}
	r := &reader{f: f, br: bufio.NewReaderSize(f, 64<<10), size: st.Size()}
	fail := func(err error) (*Header, error) { return nil, fmt.Errorf("%s: GGUF header: %w", path, err) }
	var head [24]byte
	if err := r.read(head[:4]); err != nil || string(head[:4]) != Magic {
		return nil, fmt.Errorf("%s: %w", path, ErrNotGGUF)
	}
	if err := r.read(head[4:]); err != nil {
		return fail(err)
	}
	h := &Header{Version: binary.LittleEndian.Uint32(head[4:]), KV: map[string]any{}, Skipped: map[string]bool{}}
	if h.Version != 2 && h.Version != 3 {
		return nil, fmt.Errorf("%s: GGUF version %d, the runner reads versions 2 and 3", path, h.Version)
	}
	n := binary.LittleEndian.Uint64(head[16:])
	if n > maxKV {
		return fail(fmt.Errorf("%d metadata entries", n))
	}
	for i := uint64(0); i < n; i++ {
		k, _, err := r.str(true, maxString)
		if err != nil {
			return fail(err)
		}
		t, err := r.u32()
		if err != nil {
			return fail(err)
		}
		v, err := r.value(t)
		if err != nil {
			return fail(fmt.Errorf("%s: %w", k, err))
		}
		if v != nil {
			h.KV[k] = v
		} else {
			h.Skipped[k] = true
		}
	}
	h.Arch, _ = h.KV["general.architecture"].(string)
	h.Name, _ = h.KV["general.name"].(string)
	return h, nil
}

type cacheVal struct {
	size  int64
	mtime time.Time
	h     *Header
	err   error
}

var cache sync.Map // path -> cacheVal: one entry a path, replaced when the file changes

// CachedHeader is ReadHeader cached by path, size and mtime. The returned header is shared: do
// not modify it.
func CachedHeader(path string) (*Header, error) {
	st, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	if !st.Mode().IsRegular() {
		return nil, fmt.Errorf("%s: not a regular file", path)
	}
	if v, hit := cache.Load(path); hit {
		if c := v.(cacheVal); c.size == st.Size() && c.mtime.Equal(st.ModTime()) {
			return c.h, c.err
		}
	}
	h, err := ReadHeader(path)
	cache.Store(path, cacheVal{st.Size(), st.ModTime(), h, err})
	return h, err
}

// MoE tells from the header whether the model is MoE (Stage 39): `<arch>.expert_count` > 0 =
// MoE; 0 or no key with an architecture = dense; no architecture, or a count that is not a
// whole number >= 0 = unknown (nil).
func (h *Header) MoE() *bool {
	if h.Arch == "" {
		return nil
	}
	key := h.Arch + ".expert_count"
	v, ok := h.KV[key]
	if !ok {
		if h.Skipped[key] { // an array or a long string: not a count
			return nil
		}
		return boolPtr(false)
	}
	switch n := v.(type) {
	case uint64:
		return boolPtr(n > 0)
	case int64:
		if n >= 0 {
			return boolPtr(n > 0)
		}
	}
	return nil
}

func boolPtr(b bool) *bool { return &b }

// MoE is whether a GGUF file holds a MoE model (nil when unreadable or unknown).
func MoE(path string) *bool {
	if h, err := CachedHeader(path); err == nil {
		return h.MoE()
	}
	return nil
}

// samplingKV: general.sampling.* key -> option. llama-server applies them itself (§3.7).
var samplingKV = map[string]string{"temp": "temp", "top_p": "top-p", "top_k": "top-k", "min_p": "min-p",
	"penalty_repeat": "repeat-penalty", "penalty_last_n": "repeat-last-n"}

// Sampling is the model's sampling values of a GGUF file (nil when it has none or cannot be read).
func Sampling(path string) map[string]float64 {
	h, err := CachedHeader(path)
	if err != nil {
		return nil
	}
	var out map[string]float64
	for from, key := range samplingKV {
		var v float64
		switch x := h.KV["general.sampling."+from].(type) {
		case float64:
			if math.IsNaN(x) || math.IsInf(x, 0) {
				continue
			}
			v = memopts.Float32Value(x)
		case int64:
			v = float64(x)
		case uint64:
			v = float64(x)
		default:
			continue
		}
		if out == nil {
			out = map[string]float64{}
		}
		out[key] = v
	}
	return out
}

// Family is the architecture of a GGUF file ("" when unreadable).
func Family(path string) string {
	if h, err := CachedHeader(path); err == nil {
		return h.Arch
	}
	return ""
}
