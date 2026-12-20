package llamacpp

import (
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
)

// GGUFBuilder makes small GGUF files for tests: metadata only, no tensors.
type GGUFBuilder struct {
	Version uint32
	n       uint64
	kv      []byte
}

// NewGGUF starts a version 3 file.
func NewGGUF() *GGUFBuilder { return &GGUFBuilder{Version: 3} }

func (b *GGUFBuilder) key(k string, t uint32) {
	b.kv = appendStr(b.kv, k)
	b.kv = binary.LittleEndian.AppendUint32(b.kv, t)
	b.n++
}

func appendStr(out []byte, s string) []byte {
	out = binary.LittleEndian.AppendUint64(out, uint64(len(s)))
	return append(out, s...)
}

// Str adds a string value.
func (b *GGUFBuilder) Str(k, v string) *GGUFBuilder {
	b.key(k, typeString)
	b.kv = appendStr(b.kv, v)
	return b
}

// U32 adds a uint32 value.
func (b *GGUFBuilder) U32(k string, v uint32) *GGUFBuilder {
	b.key(k, typeUint32)
	b.kv = binary.LittleEndian.AppendUint32(b.kv, v)
	return b
}

// Raw adds a value of type t with its encoded bytes.
func (b *GGUFBuilder) Raw(k string, t uint32, v []byte) *GGUFBuilder {
	b.key(k, t)
	b.kv = append(b.kv, v...)
	return b
}

// F32 adds a float32 value.
func (b *GGUFBuilder) F32(k string, v float32) *GGUFBuilder {
	return b.Raw(k, typeFloat32, binary.LittleEndian.AppendUint32(nil, math.Float32bits(v)))
}

// StrArray adds an array of strings.
func (b *GGUFBuilder) StrArray(k string, v []string) *GGUFBuilder {
	b.key(k, typeArray)
	b.kv = binary.LittleEndian.AppendUint32(b.kv, typeString)
	b.kv = binary.LittleEndian.AppendUint64(b.kv, uint64(len(v)))
	for _, s := range v {
		b.kv = appendStr(b.kv, s)
	}
	return b
}

// Bytes is the file: header, metadata, then a tensor-table stand-in (64 bytes of 0xff).
func (b *GGUFBuilder) Bytes() []byte {
	out := []byte(Magic)
	out = binary.LittleEndian.AppendUint32(out, b.Version)
	out = binary.LittleEndian.AppendUint64(out, 0)
	out = binary.LittleEndian.AppendUint64(out, b.n)
	out = append(out, b.kv...)
	for i := 0; i < 64; i++ {
		out = append(out, 0xff)
	}
	return out
}

// Write writes the file, making its folder.
func (b *GGUFBuilder) Write(path string) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	return os.WriteFile(path, b.Bytes(), 0o644)
}

// WriteTestGGUF writes a GGUF with general.architecture and general.name ("" = left out).
func WriteTestGGUF(path, arch, name string) error {
	b := NewGGUF()
	if arch != "" {
		b.Str("general.architecture", arch)
	}
	if name != "" {
		b.Str("general.name", name)
	}
	return b.Write(path)
}
