package llamacpp

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"infer-hub/internal/config"
)

func gguf(t *testing.T, dir, rel, arch string) {
	t.Helper()
	if err := WriteTestGGUF(filepath.Join(dir, rel), arch, "x"); err != nil {
		t.Fatal(err)
	}
}

func files(ms []config.Model) string {
	var out []string
	for _, m := range ms {
		out = append(out, m.File)
	}
	return strings.Join(out, " ")
}

func TestClassify(t *testing.T) {
	dir := t.TempDir()
	for _, c := range []struct {
		name, arch string
		want       Kind
	}{
		{"Muse-IQ3_XXS.gguf", "muse-glimmer", KindModel},
		{"big-00001-of-00003.gguf", "llama", KindModel},
		{"big-00002-of-00003.gguf", "llama", KindShard},
		{"BIG-00003-OF-00003.GGUF", "", KindShard},
		{"mmproj-Muse-Q4_K_M.gguf", "clip", KindVision},
		{"MMPROJ-other.gguf", "", KindVision},  // by name, header unreadable
		{"projector.gguf", "clip", KindVision}, // by architecture
		{"dflash-Muse-Q4_K_M.gguf", "dflash", KindDrafter},
		{"assistant.gguf", "dflash", KindDrafter}, // by architecture
		{"dflash2-x.gguf", "", KindDrafter},
		{"Eagle3-x.gguf", "llama", KindDrafter},
		{"dspark-x.gguf", "", KindDrafter},
		{"mtp-x.gguf", "", KindDrafter},
		{"junk.gguf", "", KindModel}, // unreadable header: a model
	} {
		p := filepath.Join(dir, c.name)
		if c.arch != "" {
			gguf(t, dir, c.name, c.arch)
		} else {
			os.WriteFile(p, []byte("not a gguf"), 0o644)
		}
		if got := Classify(p); got != c.want {
			t.Errorf("%s: %v, want %v", c.name, got, c.want)
		}
	}
	for _, c := range [][2]string{{"dflash-x.gguf", "draft-dflash"}, {"dflash2-x.gguf", "draft-dflash2"},
		{"DSPARK.gguf", "draft-dspark"}, {"eagle3.gguf", "draft-eagle3"}, {"mtp.gguf", "draft-mtp"},
		{filepath.Join(dir, "assistant.gguf"), "draft-dflash"}, {"assistant.gguf", ""}, {"model.gguf", ""}} {
		if got := DrafterSpecType(c[0]); got != c[1] {
			t.Errorf("DrafterSpecType(%s) = %q, want %q", c[0], got, c[1])
		}
	}
	if ShardIndex("a-00002-of-00004.gguf") != 2 || ShardIndex("a.gguf") != 0 {
		t.Error("ShardIndex")
	}
}

// A made models dir: a model with its shards, mmproj and drafter in a subfolder, a folder with
// two mmproj files, a lone mmproj, a top-level model.
func modelsDir(t *testing.T) string {
	dir := t.TempDir()
	gguf(t, dir, `Muse\Muse-IQ3_XXS.gguf`, "muse-glimmer")
	gguf(t, dir, `Muse\mmproj-Muse-Q4_K_M.gguf`, "clip")
	gguf(t, dir, `Muse\dflash-Muse-Q4_K_M.gguf`, "dflash")
	gguf(t, dir, `Big\big-00001-of-00002.gguf`, "llama")
	gguf(t, dir, `Big\big-00002-of-00002.gguf`, "llama")
	gguf(t, dir, `Two\two.gguf`, "qwen3")
	gguf(t, dir, `Two\mmproj-a.gguf`, "clip")
	gguf(t, dir, `Two\mmproj-b.gguf`, "clip")
	gguf(t, dir, `Lone\mmproj-lone.gguf`, "clip")
	gguf(t, dir, `top.gguf`, "llama")
	gguf(t, dir, `deep\deeper\hidden.gguf`, "llama") // two levels down: not scanned
	os.WriteFile(filepath.Join(dir, "other.basalt"), []byte("x"), 0o644)
	return dir
}

func TestScanDir(t *testing.T) {
	dir := modelsDir(t)
	ms, ts, err := Models{}.ScanDir(dir)
	if err != nil || len(ts) != 0 {
		t.Fatal(err, ts)
	}
	got := files(ms)
	for _, want := range []string{`Muse\Muse-IQ3_XXS.gguf`, `Big\big-00001-of-00002.gguf`, `Two\two.gguf`, "top.gguf"} {
		if !strings.Contains(got, want) {
			t.Errorf("%s missing from %q", want, got)
		}
	}
	if len(ms) != 4 {
		t.Errorf("models %q", got)
	}
	if _, _, err := (Models{}).ScanDir(filepath.Join(dir, "none")); err == nil {
		t.Error("missing dir: no error")
	}
}

func TestSidecars(t *testing.T) {
	dir := modelsDir(t)
	sc := Sidecars(dir, `Muse\Muse-IQ3_XXS.gguf`)
	if strings.Join(sc.Vision, ",") != `Muse\mmproj-Muse-Q4_K_M.gguf` || strings.Join(sc.Drafters, ",") != `Muse\dflash-Muse-Q4_K_M.gguf` {
		t.Fatalf("%+v", sc)
	}
	sc = Sidecars(dir, `Two\two.gguf`)
	if strings.Join(sc.Vision, ",") != `Two\mmproj-a.gguf,Two\mmproj-b.gguf` || len(sc.Drafters) != 0 {
		t.Fatalf("%+v", sc)
	}
	if sc = Sidecars(dir, "top.gguf"); len(sc.Vision)+len(sc.Drafters) != 0 {
		t.Fatalf("top: %+v", sc)
	}
	// a model outside the models dir: absolute paths
	out := t.TempDir()
	gguf(t, out, "m.gguf", "llama")
	gguf(t, out, "mmproj-m.gguf", "clip")
	if sc = Sidecars(dir, filepath.Join(out, "m.gguf")); len(sc.Vision) != 1 || sc.Vision[0] != filepath.Join(out, "mmproj-m.gguf") {
		t.Fatalf("outside: %+v", sc)
	}
	if sc = Sidecars(dir, `Gone\x.gguf`); sc.Vision == nil || sc.Drafters == nil {
		t.Fatal("nil lists")
	}
	// spec types for the editor: by name, else by the dflash architecture (review of Stage 36)
	if sc = Sidecars(dir, `Muse\Muse-IQ3_XXS.gguf`); sc.SpecTypes[`Muse\dflash-Muse-Q4_K_M.gguf`] != "draft-dflash" {
		t.Fatalf("%+v", sc.SpecTypes)
	}
	gguf(t, out, "assistant.gguf", ArchDFlash)
	if sc = Sidecars(dir, filepath.Join(out, "m.gguf")); sc.SpecTypes[filepath.Join(out, "assistant.gguf")] != "draft-dflash" {
		t.Fatalf("by arch: %+v", sc)
	}
}

func TestApplyDefaults(t *testing.T) {
	dir := modelsDir(t)
	def := func(model string) config.Profile {
		p := config.DefaultProfile("x-default", model)
		Models{}.ApplyDefaults(&p, dir, nil)
		return p
	}
	base := map[string]any{"ctx-size": json.Number("32768"), "n-gpu-layers": "auto", "fit": "on", "flash-attn": "on",
		"cache-type-k": "q8_0", "cache-type-v": "q8_0", "parallel": json.Number("1"), "jinja": true}
	check := func(p config.Profile, extra map[string]any) {
		t.Helper()
		want := map[string]any{}
		for k, v := range base {
			want[k] = v
		}
		for k, v := range extra {
			want[k] = v
		}
		if len(p.Options) != len(want) {
			t.Errorf("%s: options %v, want %v", p.Model, p.Options, want)
		}
		for k, v := range want {
			if p.Options[k] != v {
				t.Errorf("%s: %s = %#v, want %#v", p.Model, k, p.Options[k], v)
			}
		}
		if p.ContextStepDown.Enabled || !p.StrictTools.Enabled {
			t.Errorf("%s: step-down %v strict %v", p.Model, p.ContextStepDown.Enabled, p.StrictTools.Enabled)
		}
	}
	check(def(`Muse\Muse-IQ3_XXS.gguf`), map[string]any{"mmproj": `Muse\mmproj-Muse-Q4_K_M.gguf`,
		"model-draft": `Muse\dflash-Muse-Q4_K_M.gguf`, "spec-type": "draft-dflash", "mmproj-offload": false})
	check(def(`Two\two.gguf`), nil) // two mmproj: none set
	check(def("top.gguf"), nil)
	// one sidecar of a kind: no mmproj-offload
	os.Remove(filepath.Join(dir, `Muse\dflash-Muse-Q4_K_M.gguf`))
	check(def(`Muse\Muse-IQ3_XXS.gguf`), map[string]any{"mmproj": `Muse\mmproj-Muse-Q4_K_M.gguf`})
	gguf(t, dir, `Two\dflash2-two.gguf`, "dflash")
	check(def(`Two\two.gguf`), map[string]any{"model-draft": `Two\dflash2-two.gguf`, "spec-type": "draft-dflash2"})
}

// Through the store: one default profile per model (no sidecars, no shards), none again on rescan.
func TestDefaultProfilesThroughStore(t *testing.T) {
	dir := modelsDir(t)
	s, err := config.Open(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	s.SetModelKinds([]config.ModelKind{Models{}})
	ms, created, err := s.EnsureDefaultProfiles(dir)
	if err != nil || len(ms) != 4 || len(created) != 4 {
		t.Fatalf("%v %v %v", files(ms), created, err)
	}
	ps, _ := s.Profiles()
	for _, p := range ps {
		if strings.Contains(strings.ToLower(p.Model), "mmproj") || strings.Contains(p.Model, "dflash") || strings.Contains(p.Model, "-00002-of") {
			t.Errorf("profile for a sidecar: %s", p.Model)
		}
		if p.Model == `Muse\Muse-IQ3_XXS.gguf` && (p.ID != "muse-iq3_xxs-default" || p.Options["mmproj"] == nil) {
			t.Errorf("muse profile %+v", p)
		}
	}
	if _, created, err = s.EnsureDefaultProfiles(dir); err != nil || len(created) != 0 {
		t.Fatalf("rescan created %v %v", created, err)
	}
}
