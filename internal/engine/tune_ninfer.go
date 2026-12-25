package engine

import (
	"fmt"
	"regexp"

	"infer-hub/internal/config"
	"infer-hub/internal/memopts"
)

// DefaultSpec is ninfer's drafter for TargetFast when the profile has none (Qwen3.5-core and
// Flash-Next models have no DSpark drafter and use MTP instead, Muse Glimmer DFlash2, see
// DefaultSpecFor).
const DefaultSpec = "dspark"

// DefaultMTPDraftTokens is ninfer's own draft count for MTP; --spec mtp needs --draft-tokens.
const DefaultMTPDraftTokens = 3

// DraftTokensFor is the draft count added to ninfer's spec mtp: 1 on Flash-Next (fastest in the
// speed check, §8 Stage 20.5), else ninfer's own.
func DraftTokensFor(modelPath string) int {
	if memopts.Family(modelPath) == memopts.FamilyFlashNext {
		return 1
	}
	return DefaultMTPDraftTokens
}

// DefaultSpecFor is ninfer's drafter for TargetFast by model file.
func DefaultSpecFor(modelPath string) string {
	switch memopts.Family(modelPath) {
	case memopts.FamilyQwen35Core, memopts.FamilyFlashNext:
		return "mtp"
	case memopts.FamilyMuseGlimmer:
		return "dflash2"
	}
	return DefaultSpec
}

// TuneInfo: every ninfer model.
func (ninfer) TuneInfo(*config.Profile, string) TuneInfo { return TuneInfo{Drafter: true} }

func (ninfer) ExtendsContext(opts map[string]any) bool { return memopts.ExtendsContext(opts) }

// missingDrafterRE matches ninfer's "missing Use proposal/head@dspark/final_hidden".
var missingDrafterRE = regexp.MustCompile(`missing \S* ?proposal/head@(\w+)/`)

func (ninfer) TunePlan(p *config.Profile, modelsDir string, r TuneRequest) TunePlan {
	path := p.ModelPath(modelsDir)
	t := TunePlan{Probe: copyOptions(p.Options), Save: map[string]any{}, Slots: 1,
		Hint: "free VRAM, choose spec none, or a smaller kv-dtype / kv-headroom-mib (Memory / context)",
		Explain: func(msg string) string {
			if m := missingDrafterRE.FindStringSubmatch(msg); m != nil {
				return fmt.Sprintf("the model has no %s drafter (spec %s); choose another spec in the profile or the max-context target", m[1], m[1])
			}
			return ""
		}}
	t.APIKey = text(t.Probe, "api-key")
	set := func(k string, v any) { t.Probe[k], t.Save[k] = v, v }
	cur, _ := p.Options["spec"].(string)
	switch {
	case r.Spec != "":
		cur = r.Spec
	case r.Target == TargetMaxContext:
		cur = "none"
	case r.Target == TargetFast && (cur == "" || cur == "none"):
		cur = DefaultSpecFor(path)
	}
	if t.Spec = cur; cur != "" {
		set("spec", cur)
	}
	if cur == "mtp" && t.Probe["draft-tokens"] == nil {
		set("draft-tokens", DraftTokensFor(path))
	}
	if r.Parallel > 0 {
		set("max-concurrency", r.Parallel)
	}
	return t
}
