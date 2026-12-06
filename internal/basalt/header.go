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
	"os"
	"sync"
	"time"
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
		Name string `json:"name"`
		KV   struct {
			Arch string `json:"general.architecture"`
		} `json:"gguf_kv"`
	}
	if err := json.Unmarshal(buf, &m); err != nil {
		return nil, fmt.Errorf("%s: meta: %w", path, err)
	}
	h.Name, h.Arch = m.Name, m.KV.Arch
	return h, nil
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
