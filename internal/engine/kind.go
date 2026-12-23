package engine

import (
	"fmt"
	"maps"
	"slices"

	"infer-hub/internal/memopts"
)

// ModelCatalog is the engine's option catalog for one model (Stage 40): the entries of its family
// that its kind (MoE / dense) can use, all of the family's when the kind is unknown.
func ModelCatalog(e Engine, modelPath string) []memopts.Entry {
	return memopts.ForKind(e.Catalog(e.Family(modelPath)), e.MoE(modelPath))
}

// kindWarnings warns about options that only the other kind of model can use, and returns the
// options without them, for the engine's other checks (such an option needs no second warning about
// its value or what it requires). An option in a section of Basalt's (`server.name`) stays in.
func kindWarnings(e Engine, opts map[string]any, modelPath string) (warns []string, rest map[string]any) {
	moe := e.MoE(modelPath)
	if moe == nil {
		return nil, opts
	}
	entries := map[string]memopts.Entry{}
	for _, x := range e.Catalog(e.Family(modelPath)) {
		entries[x.Key] = x
	}
	rest = e.NormalizeOptions(opts)
	bare := e.BareOptions(opts)
	for _, k := range slices.Sorted(maps.Keys(bare)) {
		x, ok := entries[k]
		if !ok || x.Fits(moe) {
			continue
		}
		need, is := "MoE", "dense"
		if x.Needs == memopts.NeedsDense {
			need, is = "dense", "MoE"
		}
		warns = append(warns, fmt.Sprintf("%s is only for %s models; this model is %s", k, need, is))
		delete(rest, k)
	}
	return warns, rest
}
