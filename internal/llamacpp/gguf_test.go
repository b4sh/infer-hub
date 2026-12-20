package llamacpp

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func le32(v uint32) []byte { return binary.LittleEndian.AppendUint32(nil, v) }
func le64(v uint64) []byte { return binary.LittleEndian.AppendUint64(nil, v) }

func writeB(t *testing.T, b *GGUFBuilder) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), "m.gguf")
	if err := b.Write(p); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestReadHeaderTypes(t *testing.T) {
	for _, ver := range []uint32{2, 3} {
		b := NewGGUF()
		b.Version = ver
		b.Str("general.architecture", "muse-glimmer").Str("general.name", "Muse Glimmer 1.5 30B").
			Raw("u8", typeUint8, []byte{200}).Raw("i8", typeInt8, []byte{0xfe}).
			Raw("u16", typeUint16, []byte{0x34, 0x12}).Raw("i16", typeInt16, []byte{0xff, 0xff}).
			U32("muse-glimmer.context_length", 262144).Raw("i32", typeInt32, le32(uint32(0xfffffff6))).
			F32("f32", 0.5).Raw("bool", typeBool, []byte{1}).Raw("u64", typeUint64, le64(1<<40)).
			Raw("i64", typeInt64, le64(uint64(math.MaxUint64))).Raw("f64", typeFloat64, le64(math.Float64bits(2.25))).
			StrArray("tokenizer.ggml.tokens", []string{"a", "bb", "ccc"}).
			Raw("scores", typeArray, append(append(le32(typeFloat32), le64(3)...), make([]byte, 12)...)).
			Str("long", strings.Repeat("x", keepStr+1)).Str("after", "ok")
		h, err := ReadHeader(writeB(t, b))
		if err != nil {
			t.Fatalf("v%d: %v", ver, err)
		}
		if h.Version != ver || h.Arch != "muse-glimmer" || h.Name != "Muse Glimmer 1.5 30B" {
			t.Fatalf("v%d: %+v", ver, h)
		}
		want := map[string]any{"u8": uint64(200), "i8": int64(-2), "u16": uint64(0x1234), "i16": int64(-1),
			"muse-glimmer.context_length": uint64(262144), "i32": int64(-10), "f32": 0.5, "bool": true,
			"u64": uint64(1 << 40), "i64": int64(-1), "f64": 2.25, "after": "ok"}
		for k, v := range want {
			if h.KV[k] != v {
				t.Errorf("v%d %s = %#v, want %#v", ver, k, h.KV[k], v)
			}
		}
		for _, k := range []string{"tokenizer.ggml.tokens", "scores", "long"} {
			if _, ok := h.KV[k]; ok {
				t.Errorf("v%d %s kept", ver, k)
			}
		}
		if n, ok := h.Int("muse-glimmer.context_length"); !ok || n != 262144 {
			t.Errorf("Int = %d %v", n, ok)
		}
		if _, ok := h.Int("f32"); ok {
			t.Error("Int of a float")
		}
	}
}

func TestReadHeaderErrors(t *testing.T) {
	dir := t.TempDir()
	write := func(name string, b []byte) string {
		p := filepath.Join(dir, name)
		os.WriteFile(p, b, 0o644)
		return p
	}
	good := NewGGUF().Str("general.architecture", "llama").Str("general.name", "x").Bytes()
	if _, err := ReadHeader(write("magic.gguf", append([]byte("GGUX"), good[4:]...))); !errors.Is(err, ErrNotGGUF) {
		t.Errorf("bad magic: %v", err)
	}
	if _, err := ReadHeader(write("short.gguf", []byte("GG"))); !errors.Is(err, ErrNotGGUF) {
		t.Errorf("2 bytes: %v", err)
	}
	v1 := append([]byte(nil), good...)
	binary.LittleEndian.PutUint32(v1[4:], 1)
	if _, err := ReadHeader(write("v1.gguf", v1)); err == nil || !strings.Contains(err.Error(), "version 1") {
		t.Errorf("v1: %v", err)
	}
	// Truncated anywhere inside the metadata.
	meta := len(good) - 64
	for _, cut := range []int{10, 24, 30, meta - 3} {
		if _, err := ReadHeader(write("cut.gguf", good[:cut])); err == nil {
			t.Errorf("cut at %d: no error", cut)
		}
	}
	// An array longer than the file, a string longer than the file, an unknown type.
	b := NewGGUF().Raw("a", typeArray, append(le32(typeUint32), le64(1<<40)...))
	if _, err := ReadHeader(write("arr.gguf", b.Bytes())); err == nil {
		t.Error("huge array past the end: no error")
	}
	b = NewGGUF().Raw("s", typeString, le64(1<<62))
	if _, err := ReadHeader(write("str.gguf", b.Bytes())); err == nil {
		t.Error("huge string: no error")
	}
	b = NewGGUF().Raw("x", 99, nil)
	if _, err := ReadHeader(write("type.gguf", b.Bytes())); err == nil {
		t.Error("unknown type: no error")
	}
	if _, err := ReadHeader(filepath.Join(dir, "missing.gguf")); err == nil {
		t.Error("missing file: no error")
	}
}

// A 200 MiB array is skipped by seeking, not read: the file is sparse-ish (zeros) and the
// read must take well under a second.
func TestReadHeaderHugeArraySkipped(t *testing.T) {
	const n = 50 << 20 // uint32 values: 200 MiB
	p := filepath.Join(t.TempDir(), "big.gguf")
	b := NewGGUF().Str("general.architecture", "big").Raw("big.array", typeArray, append(le32(typeUint32), le64(n)...))
	f, err := os.Create(p)
	if err != nil {
		t.Fatal(err)
	}
	head := b.Bytes()
	head = head[:len(head)-64]
	tail := NewGGUF().Str("general.name", "after the array").Bytes()[24:]
	binary.LittleEndian.PutUint64(head[16:], 3)
	f.Write(head)
	f.Seek(int64(len(head))+n*4, 0)
	f.Write(tail)
	f.Close()
	t0 := time.Now()
	h, err := ReadHeader(p)
	if err != nil {
		t.Fatal(err)
	}
	if h.Arch != "big" || h.Name != "after the array" {
		t.Fatalf("%+v", h)
	}
	if d := time.Since(t0); d > 500*time.Millisecond {
		t.Errorf("took %v", d)
	}
}

func TestCachedHeaderAndFamily(t *testing.T) {
	p := filepath.Join(t.TempDir(), "m.gguf")
	if err := WriteTestGGUF(p, "clip", "proj"); err != nil {
		t.Fatal(err)
	}
	if Family(p) != "clip" {
		t.Fatal(Family(p))
	}
	h1, _ := CachedHeader(p)
	h2, _ := CachedHeader(p)
	if h1 != h2 {
		t.Error("not cached")
	}
	os.WriteFile(p, []byte("junk junk junk junk junk junk"), 0o644)
	os.Chtimes(p, time.Now().Add(time.Hour), time.Now().Add(time.Hour))
	if Family(p) != "" {
		t.Error("changed file not re-read")
	}
	if Family(filepath.Join(t.TempDir(), "none.gguf")) != "" || Family(t.TempDir()) != "" {
		t.Error("missing file or folder has a family")
	}
}

// Review of Stage 36: one cache entry a path, replaced when the file changes.
func TestCachedHeaderOneEntryPerPath(t *testing.T) {
	p := filepath.Join(t.TempDir(), "m.gguf")
	for i := 0; i < 3; i++ {
		if err := WriteTestGGUF(p, fmt.Sprintf("arch%d", i), ""); err != nil {
			t.Fatal(err)
		}
		os.Chtimes(p, time.Now().Add(time.Duration(i)*time.Hour), time.Now().Add(time.Duration(i)*time.Hour))
		if f := Family(p); f != fmt.Sprintf("arch%d", i) {
			t.Fatalf("%d: %q", i, f)
		}
	}
	n := 0
	cache.Range(func(k, _ any) bool {
		if k == p {
			n++
		}
		return true
	})
	if n != 1 {
		t.Fatalf("%d entries for the path", n)
	}
}

// Review of Stage 36: arrays of arrays (allowed by the GGUF spec) are skipped.
func TestReadHeaderNestedArrays(t *testing.T) {
	// [[u32 1, 2], [string "a"], [[u8 7]]]: an array of 3 arrays
	var v []byte
	v = append(v, le32(typeArray)...)
	v = append(v, le64(3)...)
	v = append(v, le32(typeUint32)...)
	v = append(v, le64(2)...)
	v = append(v, le32(1)...)
	v = append(v, le32(2)...)
	v = append(v, le32(typeString)...)
	v = append(v, le64(1)...)
	v = append(v, le64(1)...)
	v = append(v, 'a')
	v = append(v, le32(typeArray)...)
	v = append(v, le64(1)...)
	v = append(v, le32(typeUint8)...)
	v = append(v, le64(1)...)
	v = append(v, 7)
	p := filepath.Join(t.TempDir(), "n.gguf")
	if err := NewGGUF().Raw("x.nested", typeArray, v).Str("general.architecture", "nested").Write(p); err != nil {
		t.Fatal(err)
	}
	h, err := ReadHeader(p)
	if err != nil || h.Arch != "nested" {
		t.Fatalf("%+v %v", h, err)
	}
	// nested deeper than the limit: an error, not a crash
	var deep []byte
	for i := 0; i < maxArrayDepth+1; i++ {
		deep = append(deep, le32(typeArray)...)
		deep = append(deep, le64(1)...)
	}
	deep = append(deep, le32(typeUint8)...)
	deep = append(deep, le64(0)...)
	if err := NewGGUF().Raw("x.deep", typeArray, deep[12:]).Write(p); err != nil {
		t.Fatal(err)
	}
	if _, err := ReadHeader(p); err == nil || !strings.Contains(err.Error(), "nested") {
		t.Fatalf("deep: %v", err)
	}
}
