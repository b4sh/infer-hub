package llamacpp

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func moeStr(b *bool) string {
	if b == nil {
		return "unknown"
	}
	if *b {
		return "moe"
	}
	return "dense"
}

// Stage 39.1: <arch>.expert_count > 0 = MoE, 0 or missing with an architecture = dense, else unknown.
func TestMoE(t *testing.T) {
	cases := []struct {
		name string
		b    *GGUFBuilder
		want string
	}{
		{"moe", NewGGUF().Str("general.architecture", "qwen3moe").U32("qwen3moe.expert_count", 128), "moe"},
		{"dense", NewGGUF().Str("general.architecture", "llama").U32("llama.block_count", 32), "dense"},
		{"count 0", NewGGUF().Str("general.architecture", "llama").U32("llama.expert_count", 0), "dense"},
		{"other arch's count", NewGGUF().Str("general.architecture", "llama").U32("qwen3moe.expert_count", 8), "dense"},
		{"no architecture", NewGGUF().U32("llama.expert_count", 8), "unknown"},
		{"count not a number", NewGGUF().Str("general.architecture", "llama").Str("llama.expert_count", "8"), "unknown"},
		{"count float", NewGGUF().Str("general.architecture", "llama").F32("llama.expert_count", 8), "unknown"},
		{"count an array", NewGGUF().Str("general.architecture", "llama").StrArray("llama.expert_count", []string{"8"}), "unknown"},
		{"count a long string", NewGGUF().Str("general.architecture", "llama").Str("llama.expert_count", strings.Repeat("8", 5000)), "unknown"},
	}
	for _, c := range cases {
		if got := moeStr(MoE(writeB(t, c.b))); got != c.want {
			t.Errorf("%s: %s, want %s", c.name, got, c.want)
		}
	}
	bad := filepath.Join(t.TempDir(), "bad.gguf")
	os.WriteFile(bad, []byte("GGUF\x03\x00\x00\x00broken"), 0o644)
	if got := moeStr(MoE(bad)); got != "unknown" {
		t.Errorf("broken file: %s", got)
	}
	if got := moeStr(MoE(filepath.Join(t.TempDir(), "missing.gguf"))); got != "unknown" {
		t.Errorf("missing file: %s", got)
	}
}
