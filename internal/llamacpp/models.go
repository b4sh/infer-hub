package llamacpp

import (
	"encoding/json"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"

	"infer-hub/internal/config"
)

// ModelExt is the extension of llama.cpp model files.
const ModelExt = ".gguf"

// Kind is what a GGUF file is to the runner (§3.8).
type Kind int

const (
	KindModel   Kind = iota
	KindShard        // shard 2..N of a split model
	KindVision       // vision projector (mmproj)
	KindDrafter      // speculative-decoding drafter
)

// ArchVision and ArchDFlash are the architectures of the sidecars (36.1).
const (
	ArchVision = "clip"
	ArchDFlash = "dflash"
)

var shardRE = regexp.MustCompile(`(?i)-(\d{5})-of-(\d{5})\.gguf$`)

// drafterPrefixes are the file name starts of drafters with their spec-type, longest first.
var drafterPrefixes = []struct{ prefix, specType string }{
	{"dflash2", "draft-dflash2"}, {"dflash", "draft-dflash"}, {"dspark", "draft-dspark"},
	{"eagle3", "draft-eagle3"}, {"mtp", "draft-mtp"},
}

// ShardIndex returns k of a `-0000k-of-0000N.gguf` name (0 when the name has no shard suffix).
func ShardIndex(name string) int {
	m := shardRE.FindStringSubmatch(name)
	if m == nil {
		return 0
	}
	k, _ := strconv.Atoi(m[1])
	return k
}

// Classify tells a GGUF file's kind by its name and header (an unreadable header: by name only).
func Classify(path string) Kind {
	name := strings.ToLower(filepath.Base(path))
	if ShardIndex(name) > 1 {
		return KindShard
	}
	if strings.HasPrefix(name, "mmproj") {
		return KindVision
	}
	if DrafterSpecType(name) != "" {
		return KindDrafter
	}
	switch Family(path) {
	case ArchVision:
		return KindVision
	case ArchDFlash:
		return KindDrafter
	}
	return KindModel
}

// DrafterSpecType is the spec-type for a drafter file: by its name's prefix, else "draft-dflash"
// for architecture dflash; "" when it is no drafter (name only when path has no folder).
func DrafterSpecType(path string) string {
	name := strings.ToLower(filepath.Base(path))
	for _, d := range drafterPrefixes {
		if strings.HasPrefix(name, d.prefix) {
			return d.specType
		}
	}
	if filepath.Base(path) != path && Family(path) == ArchDFlash {
		return "draft-dflash"
	}
	return ""
}

// Models is llama.cpp's config.ModelKind: *.gguf in the models directory and its direct
// subfolders; shards 2..N, vision projectors and drafters are sidecars, not models (§3.8).
type Models struct{}

func (Models) ModelExt() string { return ModelExt }

// ggufFiles lists the regular *.gguf files of dir and its direct subfolders, relative to dir.
func ggufFiles(dir string) ([]config.Model, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	var out []config.Model
	add := func(rel string, e os.DirEntry) {
		if !strings.EqualFold(filepath.Ext(e.Name()), ModelExt) {
			return
		}
		info, err := e.Info()
		if err != nil || !info.Mode().IsRegular() {
			return
		}
		out = append(out, config.Model{File: rel, Size: info.Size(), ModTime: info.ModTime()})
	}
	for _, e := range entries {
		if !e.IsDir() {
			add(e.Name(), e)
			continue
		}
		sub, err := os.ReadDir(filepath.Join(dir, e.Name()))
		if err != nil {
			continue
		}
		for _, s := range sub {
			if !s.IsDir() {
				add(filepath.Join(e.Name(), s.Name()), s)
			}
		}
	}
	return out, nil
}

// ScanDir lists the GGUF models (File relative to dir). No tables: sidecars are found per model
// (Sidecars).
func (Models) ScanDir(dir string) (models, tables []config.Model, err error) {
	files, err := ggufFiles(dir)
	if err != nil {
		return nil, nil, err
	}
	models = []config.Model{}
	for _, f := range files {
		if Classify(filepath.Join(dir, f.File)) == KindModel {
			models = append(models, f)
		}
	}
	return models, []config.Model{}, nil
}

// SidecarSet is the vision projectors and drafters in one folder, relative to the models dir.
type SidecarSet struct {
	Vision   []string `json:"vision"`
	Drafters []string `json:"drafters"`
	// SpecTypes: the spec-type of each drafter (by name, else by its dflash architecture), for
	// the editor to fill in when one is picked; a drafter of unknown type is left out.
	SpecTypes map[string]string `json:"specTypes"`
}

// Sidecars lists the sidecars in the folder of model (a path relative to modelsDir, or an
// absolute one): the files the editor offers for mmproj and model-draft. Paths are relative to
// modelsDir when the folder is inside it, else absolute.
func Sidecars(modelsDir, model string) SidecarSet {
	set := SidecarSet{Vision: []string{}, Drafters: []string{}, SpecTypes: map[string]string{}}
	abs := model
	if !filepath.IsAbs(abs) {
		abs = filepath.Join(modelsDir, model)
	}
	dir := filepath.Dir(abs)
	entries, err := os.ReadDir(dir)
	if err != nil {
		return set
	}
	rel := func(name string) string {
		p := filepath.Join(dir, name)
		if r, err := filepath.Rel(modelsDir, p); err == nil && modelsDir != "" && !strings.HasPrefix(r, "..") && !filepath.IsAbs(r) {
			return r
		}
		return p
	}
	for _, e := range entries {
		if e.IsDir() || !strings.EqualFold(filepath.Ext(e.Name()), ModelExt) {
			continue
		}
		if info, err := e.Info(); err != nil || !info.Mode().IsRegular() {
			continue
		}
		switch Classify(filepath.Join(dir, e.Name())) {
		case KindVision:
			set.Vision = append(set.Vision, rel(e.Name()))
		case KindDrafter:
			r := rel(e.Name())
			set.Drafters = append(set.Drafters, r)
			if st := DrafterSpecType(filepath.Join(dir, e.Name())); st != "" {
				set.SpecTypes[r] = st
			}
		}
	}
	sort.Slice(set.Vision, func(i, j int) bool { return strings.ToLower(set.Vision[i]) < strings.ToLower(set.Vision[j]) })
	sort.Slice(set.Drafters, func(i, j int) bool { return strings.ToLower(set.Drafters[i]) < strings.ToLower(set.Drafters[j]) })
	return set
}

// ApplyDefaults: the default profile of §3.8: ctx-size 32768, n-gpu-layers auto, fit on,
// flash-attn on, q8_0 KV, parallel 1, jinja on; the folder's one vision projector as mmproj and
// its one drafter as model-draft with its spec-type; both set → mmproj-offload false. Strict on;
// step-down off (fit on).
func (Models) ApplyDefaults(p *config.Profile, modelsDir string, _ []config.Model) {
	p.Options = map[string]any{
		"ctx-size":     json.Number("32768"),
		"n-gpu-layers": "auto",
		"fit":          "on",
		"flash-attn":   "on",
		"cache-type-k": "q8_0",
		"cache-type-v": "q8_0",
		"parallel":     json.Number("1"),
		"jinja":        true,
	}
	sc := Sidecars(modelsDir, p.Model)
	if len(sc.Vision) == 1 {
		p.Options["mmproj"] = sc.Vision[0]
	}
	if len(sc.Drafters) == 1 {
		d := sc.Drafters[0]
		abs := d
		if !filepath.IsAbs(abs) {
			abs = filepath.Join(modelsDir, d)
		}
		p.Options["model-draft"] = d
		p.Options["spec-type"] = DrafterSpecType(abs)
	}
	if len(sc.Vision) == 1 && len(sc.Drafters) == 1 {
		p.Options["mmproj-offload"] = false
	}
	p.ContextStepDown.Enabled = false
	p.StrictTools.Enabled = true
}
