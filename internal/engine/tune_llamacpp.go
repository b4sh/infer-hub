package engine

import (
	"fmt"
	"os"
	"strconv"
	"strings"

	"infer-hub/internal/config"
	"infer-hub/internal/llamacpp"
)

// TuneInfo: dense models only.
func (llamaEngine) TuneInfo(p *config.Profile, modelsDir string) TuneInfo {
	if why := denseOnly(llamacpp.MoE(p.ModelPath(modelsDir))); why != "" {
		return TuneInfo{Why: why}
	}
	opts := llamacpp.NormalizeKeys(p.Options)
	var notes []string
	i := TuneInfo{Drafter: drafts(opts) || text(opts, "model-draft") != ""}
	if !i.Drafter {
		n := len(llamacpp.Sidecars(modelsDir, p.Model).Drafters)
		i.Drafter = n == 1
		if n > 1 {
			notes = append(notes, "The model's folder has several drafters: to try it with speculative decoding, pick one as model-draft in the profile first.")
		}
	}
	var has []string
	for _, k := range []string{"fit", "n-gpu-layers", "gpu-layers", "n-gpu-layers-draft", "gpu-layers-draft"} {
		if v := text(opts, k); v != "" && v != "all" && !(k == "fit" && v == "off") {
			has = append(has, k+" = "+v)
		}
	}
	if len(has) > 0 {
		notes = append(notes, fmt.Sprintf("The tries and the saved profile use fit = off with all layers on the GPU instead of the profile's %s: with fit on, llama-server moves layers to RAM instead of refusing.",
			strings.Join(has, ", ")))
	}
	i.Note = strings.Join(notes, " ")
	return i
}

func (llamaEngine) ExtendsContext(opts map[string]any) bool {
	return ropeExtends(llamacpp.NormalizeKeys(opts))
}

// drafts: the options turn on speculative decoding.
func drafts(opts map[string]any) bool {
	s := text(opts, "spec-type")
	return s != "" && s != "none"
}

// TunePlan: fit off and all layers on the GPU, or a context that does not fit would move layers to
// RAM. Even then a start proves little: the first prompt grows the compute buffers by hundreds of
// MiB and can end the server (§8 Stage 41.1), so every probe sends one.
func (llamaEngine) TunePlan(p *config.Profile, modelsDir string, r TuneRequest) TunePlan {
	path := p.ModelPath(modelsDir)
	t := TunePlan{Probe: llamacpp.NormalizeKeys(p.Options), Save: map[string]any{}, Slots: 1, WarmUp: true, CtxTrain: llamacpp.CtxTrain(path),
		Hint: "free VRAM, choose max context (no drafter), mmproj-offload off, or smaller cache-type-k / cache-type-v (Server options)"}
	set := func(k string, v any) { t.Probe[k], t.Save[k] = v, v }
	drop := func(ks ...string) {
		for _, k := range ks {
			if _, ok := t.Probe[k]; ok {
				delete(t.Probe, k)
				t.Save[k] = nil
			}
		}
	}
	delete(t.Probe, "ctx-size")
	switch {
	case r.Spec != "":
		set("spec-type", r.Spec)
	case r.Target == TargetMaxContext:
		drop("spec-type", "model-draft", "n-gpu-layers-draft", "gpu-layers-draft")
	case r.Target == TargetFast && !drafts(t.Probe):
		d := text(t.Probe, "model-draft")
		if d == "" {
			if l := llamacpp.Sidecars(modelsDir, p.Model).Drafters; len(l) == 1 { // as in the default profile
				d = l[0]
				set("model-draft", d)
			}
		}
		if st := llamacpp.DrafterSpecType(llamacpp.AbsPath(modelsDir, d)); d != "" && st != "" {
			set("spec-type", st)
		}
	}
	if t.Spec = text(t.Probe, "spec-type"); t.Spec == "" {
		t.Spec = "none" // llama-server's default
	}
	// the other spellings of the same options would come after them on the command line and win
	drop("gpu-layers", "gpu-layers-draft")
	set("fit", "off")
	set("n-gpu-layers", "all")
	if text(t.Probe, "model-draft") != "" {
		set("n-gpu-layers-draft", "all")
	}
	if r.Parallel > 0 {
		set("parallel", r.Parallel)
	}
	// without parallel llama-server makes its own slots over one shared (unified) KV
	if n, err := strconv.Atoi(text(t.Probe, "parallel")); err == nil && n > 1 && text(t.Probe, "kv-unified") != "true" {
		t.Slots = n
	}
	t.APIKey = firstKey(text(t.Probe, "api-key"), text(t.Probe, "api-key-file"))
	t.WarmUpImage = text(t.Probe, "mmproj") != "" && text(t.Probe, "mmproj-offload") != "false" && text(t.Probe, "no-mmproj-offload") != "true"
	return t
}

// firstKey is a key llama-server takes: the first of its comma-separated list, else of its key file
// (one per line, # = comment); "" = none.
func firstKey(list, file string) string {
	for _, k := range strings.Split(list, ",") {
		if k = strings.TrimSpace(k); k != "" {
			return k
		}
	}
	if file == "" {
		return ""
	}
	b, _ := os.ReadFile(file)
	for _, l := range strings.Split(string(b), "\n") {
		if l = strings.TrimSpace(l); l != "" && !strings.HasPrefix(l, "#") {
			return l
		}
	}
	return ""
}
