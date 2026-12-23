package engine

import (
	"fmt"
	"strconv"
	"strings"
)

// Targets of the parameter assistant (§4).
const (
	TargetKeep       = ""            // keep the profile's speculative decoding
	TargetFast       = "fast"        // speculative decoding on
	TargetMaxContext = "max-context" // speculative decoding off
)

// TuneInfo is what the parameter assistant offers for a profile (Stage 41).
type TuneInfo struct {
	// Why is the reason the assistant does not work with this model; "" = it does.
	Why string `json:"why,omitempty"`
	// Drafter: the model has one and it is clear which, so TargetFast is offered.
	Drafter bool `json:"drafter,omitempty"`
	// Note tells what the tries replace in the profile, or why there is no TargetFast; "" = nothing.
	Note string `json:"note,omitempty"`
}

// TuneRequest is what a run of the parameter assistant asks for.
type TuneRequest struct {
	Target   string
	Spec     string // explicit speculative decoding value; wins over Target
	Parallel int    // parallel requests; 0 = the profile's
}

// TunePlan is how the parameter assistant runs one profile on an engine.
type TunePlan struct {
	// Probe is the options of every probe, without the context (ContextKey, set per probe).
	Probe map[string]any
	// Save is what the saved profile changes in the base profile's options besides the context;
	// nil removes an option.
	Save map[string]any
	// Spec is the speculative decoding of the run, for the result; "" = the server's default.
	Spec string
	// CtxTrain is the model's training context from its file; 0 = ask the running server.
	CtxTrain int
	// Slots share the context (llama.cpp's parallel); 1 = every request may use all of it.
	Slots int
	// WarmUp: a start does not prove the fit, the first prompt allocates more; WarmUpImage: an
	// image does too.
	WarmUp, WarmUpImage bool
	// APIKey is the key the server asks for (its api-key option); "" = none.
	APIKey string
	// Hint ends the message for a model that does not fit at the smallest context.
	Hint string
	// Explain adds to a probe's error text ("" = nothing to add); nil = never.
	Explain func(msg string) string
}

// denseOnly is TuneInfo.Why for the engines whose assistant needs a dense model.
func denseOnly(moe *bool) string {
	switch {
	case moe == nil:
		return "the model file does not tell whether the model is dense, and only a dense model has a largest context to search for"
	case *moe:
		return "the experts take the VRAM the context leaves, so there is no largest context to search for"
	}
	return ""
}

func copyOptions(opts map[string]any) map[string]any {
	out := make(map[string]any, len(opts))
	for k, v := range opts {
		out[k] = v
	}
	return out
}

// text is an option's value as text; "" when it is not set.
func text(opts map[string]any, key string) string {
	v, ok := opts[key]
	if !ok || v == nil {
		return ""
	}
	return strings.TrimSpace(fmt.Sprint(v))
}

// specValue is an explicit spec as an option value: a whole number stays a number.
func specValue(s string) any {
	if n, err := strconv.Atoi(s); err == nil {
		return n
	}
	return s
}

// ropeExtends reports whether llama.cpp-style RoPE options (Basalt has the same names) stretch the
// context past the training context.
func ropeExtends(opts map[string]any) bool {
	num := func(k string) float64 { f, _ := strconv.ParseFloat(text(opts, k), 64); return f }
	freq := num("rope-freq-scale")
	return num("rope-scale") > 1 || (freq > 0 && freq < 1) || num("yarn-orig-ctx") > 0
}
