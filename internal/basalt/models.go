package basalt

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"

	"infer-hub/internal/config"
)

// ModelExt is the extension of Basalt model files.
const ModelExt = ".basalt"

// Models is Basalt's config.ModelKind: *.basalt files in the models directory and in its
// direct subfolders (`hf download --local-dir` puts each pack in its own folder).
type Models struct{}

func (Models) ModelExt() string { return ModelExt }

// ScanDir lists the .basalt files; File is relative to dir ("pack\model.basalt" for a pack in a
// subfolder). A file whose header cannot be read is still a model (family unknown). No tables.
func (Models) ScanDir(dir string) (models, tables []config.Model, err error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, nil, err
	}
	models = []config.Model{}
	add := func(rel string, e os.DirEntry) {
		if !strings.EqualFold(filepath.Ext(e.Name()), ModelExt) {
			return
		}
		info, err := e.Info()
		if err != nil || !info.Mode().IsRegular() {
			return
		}
		models = append(models, config.Model{File: rel, Size: info.Size(), ModTime: info.ModTime()})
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
	return models, []config.Model{}, nil
}

// DefaultKV is the kv a new default profile gets per family: int8 where the family has it
// (§3.4); other families keep the engine's own default.
var DefaultKV = map[string]string{"qwen4exp": "int8", "inkling2": "int8"}

// ApplyDefaults: max-context 32768, kv int8 (DefaultKV), max-running 1, ram-reserve-mib 3072,
// checkpoint-pool-mib 1024, strict on, no context step-down (elastic KV, §3.4).
func (Models) ApplyDefaults(p *config.Profile, modelsDir string, _ []config.Model) {
	p.Options = map[string]any{
		"max-context":         json.Number("32768"),
		"max-running":         json.Number("1"),
		"ram-reserve-mib":     json.Number("3072"),
		"checkpoint-pool-mib": json.Number("1024"),
	}
	if kv := DefaultKV[Family(p.ModelPath(modelsDir))]; kv != "" {
		p.Options["kv"] = kv
	}
	p.ContextStepDown.Enabled = false
	p.StrictTools.Enabled = true
}
