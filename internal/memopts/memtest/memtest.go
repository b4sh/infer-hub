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
