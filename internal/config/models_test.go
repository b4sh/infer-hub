package config

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"infer-hub/internal/memopts/memtest"
)

func modelsDir(t *testing.T, files map[string]int) string {
	t.Helper()
	dir := t.TempDir()
	for name, size := range files {
		writeFile(t, filepath.Join(dir, name), strings.Repeat("x", size))
	}
	return dir
}

func TestScanModels(t *testing.T) {
	dir := modelsDir(t, map[string]int{
		"b-model.ninfer":    3,
		"A-Model.NINFER":    5,
		"readme.txt":        1,
		"model.ninfer.part": 1,
		"sub/nested.ninfer": 1,
	})
	if err := os.Mkdir(filepath.Join(dir, "dir.ninfer"), 0o755); err != nil {
		t.Fatal(err)
	}
	ms, err := ScanModels(dir)
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, m := range ms {
		names = append(names, m.File)
	}
	if !reflect.DeepEqual(names, []string{"A-Model.NINFER", "b-model.ninfer"}) {
		t.Fatalf("got %v", names)
	}
	if ms[0].Size != 5 || ms[1].Size != 3 || ms[0].ModTime.IsZero() {
		t.Fatalf("sizes: %+v", ms)
	}
	if _, err := ScanModels(filepath.Join(dir, "missing")); err == nil {
		t.Fatal("missing dir: no error")
	}
	empty, err := ScanModels(t.TempDir())
	if err != nil || empty == nil || len(empty) != 0 {
		t.Fatalf("empty dir: %v %v", empty, err)
	}
}

func TestSlug(t *testing.T) {
	cases := map[string]string{
		"Inkling-2-Mini-GSQ-RCO-IQ3_S-ninfer-v3": "inkling-2-mini-gsq-rco-iq3_s-ninfer-v3",
		"Qwen3.8 27B (abliterated)":              "qwen3.8-27b-abliterated",
		"--._weird..name--":                      "weird.name",
		"ŻÓŁ":                                    "model",
		"":                                       "model",
	}
	for in, want := range cases {
		if got := Slug(in); got != want {
			t.Errorf("Slug(%q) = %q want %q", in, got, want)
		}
		if got := Slug(in) + "-default"; !IDPattern.MatchString(got) {
			t.Errorf("Slug(%q) gives invalid id %q", in, got)
		}
	}
	long := Slug(strings.Repeat("a", 200))
	if len(long) != 80 {
		t.Fatalf("long slug len %d", len(long))
	}
}

func TestEnsureDefaultProfiles(t *testing.T) {
	s := newStore(t)
	dir := modelsDir(t, map[string]int{
		"Inkling-2-Mini-IQ3_S.ninfer": 1,
		"Covered.ninfer":              1,
		"CoveredAbs.ninfer":           1,
		"Clash.ninfer":                1,
	})
	// covered by a relative path in other case, and by an absolute path
	if err := s.PutProfile(NewProfile("mine", "covered.NINFER")); err != nil {
		t.Fatal(err)
	}
	if err := s.PutProfile(NewProfile("abs", filepath.Join(dir, "coveredabs.ninfer"))); err != nil {
		t.Fatal(err)
	}
	// takes the id a default profile of Clash.ninfer would get, but points elsewhere
	if err := s.PutProfile(NewProfile("clash-default", `D:\elsewhere\x.ninfer`)); err != nil {
		t.Fatal(err)
	}

	models, created, err := s.EnsureDefaultProfiles(dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(models) != 4 {
		t.Fatalf("models: %+v", models)
	}
	if !reflect.DeepEqual(created, []string{"clash-default-2", "inkling-2-mini-iq3_s-default"}) {
		t.Fatalf("created: %v", created)
	}
	p, err := s.Profile("inkling-2-mini-iq3_s-default")
	if err != nil {
		t.Fatal(err)
	}
	want := StepDown{true, 8192, 16384}
	if p.Source != SourceDefault || p.Model != "Inkling-2-Mini-IQ3_S.ninfer" || p.Name != "Inkling-2-Mini-IQ3_S" ||
		p.ContextStepDown != want || !p.StrictTools.Enabled ||
		p.Options["max-context"] != json.Number("16384") || p.Options["spec"] != "none" || len(p.Options) != 2 {
		t.Fatalf("default profile: %+v", p)
	}
	if !p.ModelExists(dir) {
		t.Fatal("model should exist")
	}

	// idempotent
	_, again, err := s.EnsureDefaultProfiles(dir)
	if err != nil || len(again) != 0 {
		t.Fatalf("second run: %v %v", again, err)
	}
	ps, _ := s.Profiles()
	if len(ps) != 5 {
		t.Fatalf("profiles: %d", len(ps))
	}
	if got := ProfilesForModel(ps, dir, "Covered.ninfer"); !reflect.DeepEqual(got, []string{"mine"}) {
		t.Fatalf("ProfilesForModel: %v", got)
	}

	// a removed model leaves its profile, which then reports the missing file
	if err := os.Remove(filepath.Join(dir, "Inkling-2-Mini-IQ3_S.ninfer")); err != nil {
		t.Fatal(err)
	}
	if _, again, _ := s.EnsureDefaultProfiles(dir); len(again) != 0 {
		t.Fatalf("after removal: %v", again)
	}
	p, err = s.Profile("inkling-2-mini-iq3_s-default")
	if err != nil || p.ModelExists(dir) {
		t.Fatalf("missing model: %v exists=%v", err, p.ModelExists(dir))
	}
}

func TestEnsureDefaultProfilesErrors(t *testing.T) {
	s := newStore(t)
	if _, _, err := s.EnsureDefaultProfiles(""); err == nil {
		t.Fatal("empty dir accepted")
	}
	if _, _, err := s.EnsureDefaultProfiles(filepath.Join(t.TempDir(), "nope")); err == nil {
		t.Fatal("missing dir accepted")
	}
	if _, err := os.Stat(s.profilesPath()); !os.IsNotExist(err) {
		t.Fatal("profiles.json written on error")
	}
}

// n-gram tables (§3.3): tables and other non-model files are not models; a default profile gets
// the table when exactly one matches a model that stores its table separately.
func TestScanModelDirTables(t *testing.T) {
	dir := t.TempDir()
	memtest.Write(t, dir, "Qwen4-35B.ninfer", memtest.Qwen4Model(248320, 3, 8, false))
	memtest.Write(t, dir, "Qwen4-ngram-table.ninfer", memtest.NgramTable(248320, 3, 8))
	memtest.Write(t, dir, "Other-table.ninfer", memtest.NgramTable(1000, 2, 4))
	memtest.Write(t, dir, "vision-only.ninfer", `{"components":{"vision":{"config":{"model_type":"v"}}}}`)
	writeFile(t, filepath.Join(dir, "unreadable.ninfer"), "x")
	models, tables, err := ScanModelDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	names := func(l []Model) []string {
		out := []string{}
		for _, m := range l {
			out = append(out, m.File)
		}
		return out
	}
	if got := names(models); !reflect.DeepEqual(got, []string{"Qwen4-35B.ninfer", "unreadable.ninfer"}) {
		t.Fatalf("models %v", got)
	}
	if got := names(tables); !reflect.DeepEqual(got, []string{"Other-table.ninfer", "Qwen4-ngram-table.ninfer"}) {
		t.Fatalf("tables %v", got)
	}
	if ms, err := ScanModels(dir); err != nil || !reflect.DeepEqual(names(ms), names(models)) {
		t.Fatalf("ScanModels %v %v", names(ms), err)
	}
	if got := MatchingTables(dir, filepath.Join(dir, "Qwen4-35B.ninfer"), tables); !reflect.DeepEqual(got, []string{"Qwen4-ngram-table.ninfer"}) {
		t.Fatalf("matching %v", got)
	}
	if got := MatchingTables(dir, filepath.Join(dir, "unreadable.ninfer"), tables); len(got) != 0 {
		t.Fatalf("matching unreadable %v", got)
	}
}

func TestDefaultProfileNgramTable(t *testing.T) {
	cases := []struct {
		name   string
		tables map[string]string
		bound  bool
		want   any
	}{
		{"one matching", map[string]string{"t1.ninfer": memtest.NgramTable(248320, 3, 8), "other.ninfer": memtest.NgramTable(248320, 2, 8)}, false, "t1.ninfer"},
		{"two matching", map[string]string{"t1.ninfer": memtest.NgramTable(248320, 3, 8), "t2.ninfer": memtest.NgramTable(248320, 3, 8)}, false, nil},
		{"none matching", map[string]string{"other.ninfer": memtest.NgramTable(248320, 3, 4)}, false, nil},
		{"no tables", nil, false, nil},
		{"model binds its table", map[string]string{"t1.ninfer": memtest.NgramTable(248320, 3, 8)}, true, nil},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			s := newStore(t)
			dir := t.TempDir()
			memtest.Write(t, dir, "Qwen4.ninfer", memtest.Qwen4Model(248320, 3, 8, c.bound))
			for name, m := range c.tables {
				memtest.Write(t, dir, name, m)
			}
			_, created, err := s.EnsureDefaultProfiles(dir)
			if err != nil || !reflect.DeepEqual(created, []string{"qwen4-default"}) { // tables get no profile
				t.Fatalf("created %v %v", created, err)
			}
			p, _ := s.Profile("qwen4-default")
			if got := p.Options["ngram-table"]; got != c.want {
				t.Fatalf("ngram-table %v, want %v", got, c.want)
			}
			// Stage 20.5: the fastest lossless options
			if p.Options["spec"] != "mtp" || p.Options["draft-tokens"] != json.Number("1") || p.Options["cuda-graph"] != true ||
				p.Options["expert-residency"] != "host" {
				t.Fatalf("options %v", p.Options)
			}
		})
	}
}
