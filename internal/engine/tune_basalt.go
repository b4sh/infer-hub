package engine

import (
	"fmt"

	"infer-hub/internal/basalt"
	"infer-hub/internal/config"
)

// TuneInfo: dense models only. An MoE pack's expert cache takes the VRAM the context leaves.
func (basaltEngine) TuneInfo(p *config.Profile, modelsDir string) TuneInfo {
	path := p.ModelPath(modelsDir)
	if why := denseOnly(basalt.MoE(path)); why != "" {
		return TuneInfo{Why: why}
	}
	i := TuneInfo{Drafter: basalt.HasDrafter(path)}
	if v := text(basalt.BareNames(p.Options), "kv-pool"); v != "" && v != "full" {
		i.Note = fmt.Sprintf("The tries use kv-pool = full instead of the profile's %s; the saved profile keeps it.", v)
	}
	return i
}

func (basaltEngine) ExtendsContext(opts map[string]any) bool {
	return ropeExtends(basalt.BareNames(opts))
}

// TunePlan: with kv-pool full Basalt allocates every slot's whole context at start and refuses the
// start when it does not fit, so a start proves the fit. The saved profile does not get it.
func (basaltEngine) TunePlan(p *config.Profile, modelsDir string, r TuneRequest) TunePlan {
	path := p.ModelPath(modelsDir)
	t := TunePlan{Probe: basalt.NormalizeKeys(p.Options), Save: map[string]any{}, Slots: 1, CtxTrain: basalt.CtxTrain(path),
		Hint: "free VRAM, turn speculative decoding off (spec 0), or choose a smaller kv or vram-reserve-mib (Server options)"}
	// an option may be stored under a section (`engine.spec`); the same one in two sections is an error
	drop := func(name string, save bool) {
		for k := range t.Probe {
			if basalt.BareName(k) == name {
				delete(t.Probe, k)
				if save {
					t.Save[k] = nil
				}
			}
		}
	}
	set := func(name string, v any) {
		drop(name, true)
		t.Probe[name], t.Save[name] = v, v
	}
	drop("max-context", true)
	drop("kv-pool", false)
	t.Probe["kv-pool"] = "full"

	spec := text(basalt.BareNames(p.Options), "spec")
	switch {
	case r.Spec != "":
		spec = r.Spec
		set("spec", specValue(spec))
	case r.Target == TargetMaxContext:
		spec = "0"
		set("spec", 0)
	case r.Target == TargetFast && (spec == "0" || spec == "1"): // 1 is no speculation either
		spec = "" // the pack's drafter decides
		drop("spec", true)
	}
	t.Spec = spec
	if r.Parallel > 0 {
		set("max-running", r.Parallel)
	}
	return t
}
