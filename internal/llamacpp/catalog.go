package llamacpp

import (
	"infer-hub/internal/memopts"
)

func fl(v float64) *float64 { return &v }

// CacheTypes are the KV cache types of --cache-type-k / -v (§3.8).
var CacheTypes = []string{"f16", "bf16", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1", "f8_e4m3"}

// SpecTypes are the values of --spec-type (llama-server --help, build 13516).
var SpecTypes = []string{"none", "draft-simple", "draft-eagle3", "draft-mtp", "draft-dflash", "draft-dspark",
	"draft-dflash2", "draft-lilicorr", "ngram-simple", "ngram-map-k", "ngram-map-k4v", "ngram-mod", "ngram-cache"}

// catalog is the llama.cpp option catalog (§3.8): fields, help and warnings, not an allow list
// (§3.6). Sampling options use llama.cpp's names (§3.7).
var catalog = []memopts.Entry{
	{Key: "ctx-size", Type: memopts.TypeInt, Min: fl(0), Family: memopts.FamilyAll,
		Default: "the model's", Help: "context size (tokens); 0 = the model's; with fit on and no value, fit picks it"},
	{Key: "n-gpu-layers", Type: memopts.TypeInt, Min: fl(0), Auto: true, Words: []string{"all"}, Family: memopts.FamilyAll,
		Default: "auto", Help: "layers in VRAM: a number, auto or all; the rest run from RAM"},
	{Key: "fit", Type: memopts.TypeEnum, Values: []string{"on", "off"}, Family: memopts.FamilyAll,
		Default: "on", Help: "fit the options left unset to free VRAM (layers, context); a set context is kept"},
	{Key: "fit-target", Type: memopts.TypeInt, Min: fl(0), Family: memopts.FamilyAll,
		Default: "1024", Help: "VRAM (MiB) fit leaves free"},
	{Key: "flash-attn", Type: memopts.TypeEnum, Values: []string{"on", "off", "auto"}, Family: memopts.FamilyAll,
		Default: "auto", Help: "flash attention; a quantized KV cache needs it"},
	{Key: "cache-type-k", Type: memopts.TypeEnum, Values: CacheTypes, Family: memopts.FamilyAll,
		Default: "f16", Help: "KV cache type for K"},
	{Key: "cache-type-v", Type: memopts.TypeEnum, Values: CacheTypes, Family: memopts.FamilyAll,
		Default: "f16", Help: "KV cache type for V"},
	{Key: "parallel", Type: memopts.TypeInt, Min: fl(1), Max: fl(64), Family: memopts.FamilyAll,
		Default: "auto", Help: "requests served at the same time (slots); the context is split among them"},
	{Key: "mmproj", Type: memopts.TypePath, Family: memopts.FamilyAll,
		Help: "vision projector file (image input), in the model's folder"},
	{Key: "mmproj-offload", Type: memopts.TypeBool, Family: memopts.FamilyAll,
		Default: "true", Help: "vision projector on the GPU; off = on the CPU (slow images, more VRAM for text)"},
	{Key: "model-draft", Type: memopts.TypePath, Family: memopts.FamilyAll,
		Help: "drafter file for speculative decoding, in the model's folder"},
	{Key: "spec-type", Type: memopts.TypeEnum, Values: SpecTypes, Family: memopts.FamilyAll,
		Default: "none", Help: "speculative decoding type; draft-* types need model-draft"},
	{Key: "n-gpu-layers-draft", Type: memopts.TypeInt, Min: fl(0), Auto: true, Words: []string{"all"}, Family: memopts.FamilyAll,
		Default: "auto", Help: "drafter layers in VRAM: a number, auto or all"},
	{Key: "jinja", Type: memopts.TypeBool, Family: memopts.FamilyAll,
		Default: "true", Help: "the model's chat template; parses tool calls"},
	{Key: "reasoning-budget", Type: memopts.TypeInt, Min: fl(-1), Family: memopts.FamilyAll,
		Default: "-1", Help: "thinking tokens: -1 = no limit, 0 = no thinking"},
	{Key: "temp", Type: memopts.TypeFloat, Min: fl(0), Family: memopts.FamilyAll,
		Default: "the model's", Help: "default temperature (0 = greedy); a request's own value wins"},
	{Key: "top-p", Type: memopts.TypeFloat, Min: fl(0), Max: fl(1), Family: memopts.FamilyAll,
		Default: "the model's", Help: "default top-p (1 = off)"},
	{Key: "top-k", Type: memopts.TypeInt, Min: fl(0), Family: memopts.FamilyAll,
		Default: "the model's", Help: "default top-k (0 = off)"},
	{Key: "min-p", Type: memopts.TypeFloat, Min: fl(0), Max: fl(1), Family: memopts.FamilyAll,
		Default: "0.05", Help: "default min-p (0 = off)"},
	{Key: "presence-penalty", Type: memopts.TypeFloat, Family: memopts.FamilyAll,
		Default: "0", Help: "default presence penalty"},
	{Key: "frequency-penalty", Type: memopts.TypeFloat, Family: memopts.FamilyAll,
		Default: "0", Help: "default frequency penalty"},
	{Key: "repeat-penalty", Type: memopts.TypeFloat, Min: fl(0), Family: memopts.FamilyAll,
		Default: "1", Help: "default repetition penalty (1 = off)"},
	{Key: "repeat-last-n", Type: memopts.TypeInt, Min: fl(-1), Family: memopts.FamilyAll,
		Default: "64", Help: "tokens the repetition penalty looks back on (0 = off, -1 = context)"},
	{Key: "seed", Type: memopts.TypeInt, Family: memopts.FamilyAll,
		Default: "random", Help: "default sampling seed"},
}

// Catalog is the option catalog; the same for every family.
func Catalog(string) []memopts.Entry {
	out := make([]memopts.Entry, len(catalog))
	for i, e := range catalog {
		e.Values = append([]string(nil), e.Values...)
		e.Words = append([]string(nil), e.Words...)
		out[i] = e
	}
	return out
}
