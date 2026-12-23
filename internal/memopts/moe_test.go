package memopts

import (
	"os"
	"path/filepath"
	"testing"

	"infer-hub/internal/memopts/memtest"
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

// Stage 39.1: the rule at MoEOfConfig, on the text component only.
func TestMoE(t *testing.T) {
	text := func(cfg string) string {
		return `{"components":{"text":{"config":` + cfg + `},"vision":{"config":{"model_type":"v","num_experts":0}}}}`
	}
	cases := []struct {
		name, manifest, want string
	}{
		// trimmed from the local Qwen3.6 27B files (2026-12-23)
		{"dense qwen3_5_text", text(`{"model_type":"qwen3_5_text","architectures":["Qwen3_5ForCausalLM"],"intermediate_size":17408,"hidden_size":5120}`), "dense"},
		{"moe num_experts", text(`{"model_type":"qwen3_5_moe_text","num_experts":256,"moe_intermediate_size":512}`), "moe"},
		{"moe num_local_experts", text(`{"model_type":"mixtral","num_local_experts":8,"intermediate_size":14336}`), "moe"},
		{"moe n_routed_experts", text(`{"model_type":"deepseek_v3","n_routed_experts":256}`), "moe"},
		{"expert count 0", text(`{"model_type":"qwen3_5_text","num_experts":0,"intermediate_size":17408}`), "dense"},
		{"moe in type", text(`{"model_type":"foo_moe","intermediate_size":1024}`), "moe"},
		{"moe in architecture", text(`{"model_type":"foo","architectures":["FooMoeForCausalLM"],"intermediate_size":1024}`), "moe"},
		{"expert key without count", text(`{"model_type":"qwen4_exp_text","shared_expert_intermediate_size":512,"intermediate_size":1024}`), "unknown"},
		{"no ffn width", text(`{"model_type":"qwen4_exp_text","architectures":["Qwen4ExpForCausalLM"]}`), "unknown"},
		{"count a string", text(`{"model_type":"x","num_experts":"8"}`), "unknown"},
		{"count null", text(`{"model_type":"qwen3_moe","num_experts":null,"intermediate_size":1024}`), "unknown"},
		{"0 and another count > 0", text(`{"model_type":"x","num_experts":0,"n_routed_experts":64}`), "moe"},
		{"0 and another count null", text(`{"model_type":"x","num_experts":0,"n_routed_experts":null}`), "unknown"},
		{"moe key without count", text(`{"model_type":"x","moe_intermediate_size":512,"intermediate_size":1024}`), "unknown"},
		{"no text component", `{"components":{"ngram":{"config":{"model_type":"n","vocab_size":1}}}}`, "unknown"},
	}
	for _, c := range cases {
		p := memtest.Write(t, t.TempDir(), "m.ninfer", c.manifest)
		if got := moeStr(MoE(p)); got != c.want {
			t.Errorf("%s: %s, want %s", c.name, got, c.want)
		}
	}
	bad := filepath.Join(t.TempDir(), "bad.ninfer")
	os.WriteFile(bad, []byte("NINFER\x00\x03broken"), 0o644)
	if got := moeStr(MoE(bad)); got != "unknown" {
		t.Errorf("broken file: %s", got)
	}
}
