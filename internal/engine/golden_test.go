package engine

import (
	"flag"
	"os"
	"path/filepath"
	"runtime"
	"testing"
	"time"

	"infer-hub/internal/config"
	"infer-hub/internal/launch"
)

var update = flag.Bool("update", false, "rewrite the golden launch files")

// goldenProfiles are sample profiles holding every option that was a field before Stage 40, set
// for a model of either kind, plus free ones.
var goldenProfiles = []config.Profile{
	{ID: "ninfer", Model: "Qwen4-35B-A3B.ninfer", Options: map[string]any{
		"model-id": "m", "max-context": 65536, "spec": "mtp", "draft-tokens": 1, "vision": true, "vision-residency": "resident",
		"ngram-table": "t.ninfer", "ngram-residency": "disk", "ngram-ram-mib": 4096, "kv-resident": "all", "kv-dtype": "int8",
		"expert-residency": "host", "expert-host-mib": 8192, "expert-route-bias": 0.25, "expert-cache-mib": "auto",
		"host-cache-mib": 4096, "cuda-graph": false, "default-reasoning-effort": "high", "reasoning-loop": "conclude",
		"embedding-residency": "device", "kv-headroom-mib": 2048, "max-concurrency": 2, "temperature": 0.6, "prefill-chunk": 2048}},
	{ID: "ninfer-dense", Model: "Qwen3.8-27B.ninfer", Options: map[string]any{
		"max-context": 32768, "spec": "none", "expert-residency": "disk", "expert-cache-mib": 1024, "expert-route-bias": 0.1}},
	{ID: "basalt", Model: "Qwen4-35B-A3B.basalt", Options: map[string]any{
		"max-context": 163840, "kv": "int8", "max-running": 1, "spec": 3, "drafter": "mtp", "vision": "dynamic", "reasoning-effort": "high",
		"ram-reserve-mib": 1024, "checkpoint-pool-mib": 1024, "resident-budget-gib": 6.5, "vram-reserve-mib": 512, "top-k": 20,
		"ple-io": "ram", "kv-resident": 20480, "conversation-cache-mib": 4096, "conversation-cache-disk-mib": 8192,
		"engine.suffix-draft": true, "server.api-key": "k"}},
	{ID: "basalt-dense", Model: "Muse-Glimmer.basalt", Options: map[string]any{
		"max-context": 65536, "spec": 0, "resident-budget-gib": 4, "ple-io": "direct", "drafter": "dflash2"}},
	{ID: "llamacpp", Model: "M/M.gguf", Options: map[string]any{
		"ctx-size": 102400, "n-gpu-layers": "all", "fit": "on", "fit-target": 512, "flash-attn": "on", "cache-type-k": "q8_0", "cache-type-v": "q8_0",
		"parallel": 1, "mmproj": "M/mmproj.gguf", "mmproj-offload": false, "model-draft": "M/dflash.gguf", "spec-type": "draft-dflash",
		"n-gpu-layers-draft": 10, "jinja": true, "reasoning-budget": 0, "temp": 0.5, "ubatch-size": 1024, "load-mode": "none",
		"kv-offload": false, "cache-ram": 0, "n-cpu-moe": 10, "moe-cache-mib": 2048, "n-cpu-ffn": 4, "no-warmup": true}},
}

// Stage 40.5: the launch files of existing profiles are byte-identical to those made before the
// stage (testdata/launch was written by the code before it).
func TestLaunchFilesUnchanged(t *testing.T) {
	if runtime.GOOS != "windows" {
		t.Skip("Windows paths")
	}
	for i := range goldenProfiles {
		p := config.NewProfile(goldenProfiles[i].ID, goldenProfiles[i].Model)
		p.Options = goldenProfiles[i].Options
		e := ForProfile(&p)
		p.Options = e.NormalizeOptions(p.Options)
		l, err := e.Build(launch.Input{Profile: &p, ModelsDir: `C:\nowhere\models`, Version: "0", Now: time.Unix(0, 0).UTC(), Port: 8081})
		if err != nil {
			t.Fatalf("%s: %v", p.ID, err)
		}
		f := filepath.Join("testdata", "launch", p.ID+e.LaunchExt())
		if *update {
			os.MkdirAll(filepath.Dir(f), 0o755)
			if err := os.WriteFile(f, []byte(l.Ini), 0o644); err != nil {
				t.Fatal(err)
			}
			continue
		}
		want, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		if l.Ini != string(want) {
			t.Errorf("%s changed:\n%s\nwant:\n%s", f, l.Ini, want)
		}
	}
}
