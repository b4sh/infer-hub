// Package memtest builds synthetic .ninfer files for tests (header + manifest, no weights).
package memtest

import (
	"encoding/binary"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// File builds a .ninfer header with a manifest (padded with blanks like real files).
func File(manifest string, pad int) []byte {
	body := manifest + strings.Repeat(" ", pad)
	b := append([]byte("NINFER\x00\x03"), make([]byte, 24)...)
	binary.LittleEndian.PutUint64(b[8:16], uint64(len(body)))
	b = append(b, body...)
	return append(b, `{"tokenizer":"data"}`...)
}

// Qwen4Model is a trimmed copy of the real Qwen4 model manifest (§8, Stage 20.1); bound = the
// model binds its own n-gram table.
func Qwen4Model(vocab, ngram, heads int, bound bool) string {
	b := `{}`
	if bound {
		b = `{"ngram/table":{"object":"weight/000000"}}`
	}
	return fmt.Sprintf(`{"components":{"text":{"config":{"model_type":"qwen4_exp_text","architectures":["Qwen4ExpForCausalLM"]}},`+
		`"ngram":{"config":{"model_type":"qwen4_exp_ngram","vocab_size":%d,"ngram_size":%d,"heads_per_ngram":%d}},`+
		`"vision":{"config":{"model_type":"qwen3_5_moe_vision"}},"mtp":{"config":{"architectures":["Qwen4ExpMTP"]}}},"bindings":%s}`,
		vocab, ngram, heads, b)
}

// NgramTable is a trimmed copy of the real Qwen4 n-gram table manifest.
func NgramTable(vocab, ngram, heads int) string {
	return fmt.Sprintf(`{"components":{"ngram":{"config":{"model_type":"qwen4_exp_ngram","vocab_size":%d,"ngram_size":%d,"heads_per_ngram":%d,"row_width":128}}},`+
		`"bindings":{"ngram/table":{"object":"weight/000000"}},"metadata":{}}`, vocab, ngram, heads)
}

// Write writes File(manifest, 64) to dir/name and returns its path.
func Write(t testing.TB, dir, name, manifest string) string {
	t.Helper()
	p := filepath.Join(dir, name)
	if err := os.WriteFile(p, File(manifest, 64), 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

// WithGenerationConfig builds a .ninfer text model whose manifest lists cfg as its
// generation_config.json, stored after another resource; shift moves the listed offset (a broken
// file).
func WithGenerationConfig(cfg string, shift int) []byte {
	other := `{"tokenizer":"data"}` // what File puts at offset 0
	man := fmt.Sprintf(`{"components":{"text":{"config":{"model_type":"qwen3_5_text","intermediate_size":8}}},"objects":[`+
		`{"id":"weight/000000","offset":0,"shape":[1]},`+
		`{"id":"resource/text/generation_config.json","encoding":"raw_bytes_v1","offset":%d,"bytes":%d,"kind":"resource"}]}`,
		len(other)+shift, len(cfg))
	return append(File(man, 64), cfg...)
}

// MuseModel is a trimmed copy of the real Muse Glimmer manifest (format version 4, Stage 42).
const MuseModel = `{"components":{"dflash2":{"config":{"model_type":"muse_glimmer_dflash2","intermediate_size":19968}},` +
	`"text":{"config":{"architectures":["MuseGlimmerForCausalLM"],"intermediate_size":19968,"max_position_embeddings":1048576,` +
	`"model_type":"muse_glimmer","num_hidden_layers":52}},"vision":{"config":{"model_type":"muse_glimmer_vision"}}},` +
	`"metadata":{"name":"Muse-Glimmer"},"provenance":{"converter":"ninfer-v4"}}`

// File4 builds a .ninfer file of format version 4 (Stage 42) with the manifest and, unless cfg is
// "", a generation_config.json stored after another resource.
func File4(manifest, cfg string) []byte {
	le := binary.LittleEndian
	names, objects, data := []byte{0}, []byte{}, []byte{}
	add := func(name, content string) {
		o := make([]byte, 48)
		le.PutUint32(o, uint32(len(names)))
		le.PutUint64(o[24:], uint64(len(data)))
		le.PutUint64(o[32:], uint64(len(content)))
		names = append(names, name+"\x00"...)
		objects, data = append(objects, o...), append(data, content...)
	}
	add("resource/text/tokenizer.json", `{"tokenizer":"data"}`)
	if cfg != "" {
		add("resource/text/generation_config.json", cfg)
	}
	sections := []struct {
		id   uint32
		data []byte
	}{{1, names}, {2, make([]byte, 12)}, {3, objects}, {8, nil}, {9, []byte(manifest)}}
	area := make([]byte, 16)
	le.PutUint32(area, uint32(len(sections)))
	off := len(area) + 24*len(sections)
	for _, s := range sections {
		e := make([]byte, 24)
		le.PutUint32(e, s.id)
		le.PutUint32(e[4:], 1)
		le.PutUint64(e[8:], uint64(off))
		le.PutUint64(e[16:], uint64(len(s.data)))
		area, off = append(area, e...), off+len(s.data)
	}
	for _, s := range sections {
		area = append(area, s.data...)
	}
	b := append([]byte("NINFER\x00\x04"), make([]byte, 24)...)
	le.PutUint64(b[8:], uint64(len(area)))
	b = append(b, area...)
	for len(b)%4096 != 0 {
		b = append(b, 0)
	}
	return append(b, data...)
}
