package basalt

import (
	"os"
	"path/filepath"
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

// Stage 39.1: gguf_kv["<arch>.expert_count"] > 0 = MoE, 0 or missing with an architecture =
// dense, else unknown.
func TestMoE(t *testing.T) {
	cases := []struct {
		name string
		kv   map[string]any
		want string
	}{
		{"moe", map[string]any{"general.architecture": "qwen4exp", "qwen4exp.expert_count": 256}, "moe"},
		{"dense", map[string]any{"general.architecture": "muse", "muse.block_count": 48}, "dense"},
		{"count 0", map[string]any{"general.architecture": "muse", "muse.expert_count": 0}, "dense"},
		{"no architecture", map[string]any{"x.expert_count": 8}, "unknown"},
		{"architecture not a string", map[string]any{"general.architecture": 3}, "unknown"},
		{"count a string", map[string]any{"general.architecture": "g", "g.expert_count": "8"}, "unknown"},
		{"count negative", map[string]any{"general.architecture": "g", "g.expert_count": -1}, "unknown"},
		{"count fraction", map[string]any{"general.architecture": "g", "g.expert_count": 1.5}, "unknown"},
		{"count null", map[string]any{"general.architecture": "g", "g.expert_count": nil}, "unknown"},
		{"count an array", map[string]any{"general.architecture": "g", "g.expert_count": []int{8}}, "unknown"},
	}
	for _, c := range cases {
		p := filepath.Join(t.TempDir(), "m.basalt")
		if err := WriteTestPackKV(p, "M", c.kv); err != nil {
			t.Fatal(err)
		}
		if got := moeStr(MoE(p)); got != c.want {
			t.Errorf("%s: %s, want %s", c.name, got, c.want)
		}
	}
	bad := filepath.Join(t.TempDir(), "bad.basalt")
	os.WriteFile(bad, append([]byte("BASALTMF"), make([]byte, 100)...), 0o644)
	if got := moeStr(MoE(bad)); got != "unknown" {
		t.Errorf("broken file: %s", got)
	}
}
