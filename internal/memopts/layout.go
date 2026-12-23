package memopts

import "sort"

// Needs of an entry (Stage 40): the kind of model that can use the option; "" = both.
const (
	NeedsMoE   = "moe"
	NeedsDense = "dense"
)

// Sections of the profile editor an entry is a field of (§5.1). An entry without a section is no
// field: it is checked, and shown as a Custom options row.
const (
	SectionServer   = "server"   // Server options: changes the use of VRAM, RAM or SSD
	SectionBehavior = "behavior" // Model behavior: request defaults and other settings
	SectionSampling = "sampling" // Sampling defaults (§3.7)
)

// Groups of Server options, in the editor's order.
const (
	GroupWeights  = "Weights"
	GroupKV       = "KV cache"
	GroupDrafter  = "Drafter"
	GroupImages   = "Images"
	GroupReserves = "Reserves and caches"
)

// Groups is every group in the editor's order.
var Groups = []string{GroupWeights, GroupKV, GroupDrafter, GroupImages, GroupReserves}

// Place is one part of the editor's layout: the fields of a section (and group), in order.
type Place struct {
	Section string
	Group   string
	Keys    []string
}

// Arrange gives the entries their section and group and puts them in the layout's order; entries
// the layout does not name keep their order at the end, without a section.
func Arrange(entries []Entry, layout []Place) []Entry {
	type at struct {
		pos            int
		section, group string
	}
	where := map[string]at{}
	for _, p := range layout {
		for _, k := range p.Keys {
			where[k] = at{len(where), p.Section, p.Group}
		}
	}
	pos := func(e *Entry) int {
		if w, ok := where[e.Key]; ok {
			return w.pos
		}
		return len(where)
	}
	for i := range entries {
		w := where[entries[i].Key]
		entries[i].Section, entries[i].Group = w.section, w.group
	}
	sort.SliceStable(entries, func(a, b int) bool { return pos(&entries[a]) < pos(&entries[b]) })
	return entries
}

// Fits reports whether a model of a kind can use the option; an unknown kind (nil) can use all.
func (e *Entry) Fits(moe *bool) bool {
	return moe == nil || e.Needs == "" || (e.Needs == NeedsMoE) == *moe
}

// ForKind returns the entries a MoE (true), dense (false) or unknown (nil) model can use, with the
// help text of that kind.
func ForKind(entries []Entry, moe *bool) []Entry {
	out := []Entry{}
	for _, e := range entries {
		if !e.Fits(moe) {
			continue
		}
		h := ""
		if moe != nil && *moe {
			h = e.HelpMoE
		} else if moe != nil {
			h = e.HelpDense
		}
		if h != "" {
			e.Help = h
		}
		out = append(out, e)
	}
	return out
}
