package config

import (
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func newStore(t *testing.T) *Store {
	t.Helper()
	s, err := Open(filepath.Join(t.TempDir(), "cfg"))
	if err != nil {
		t.Fatal(err)
	}
	return s
}

func writeFile(t *testing.T, path, text string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(text), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestResolveDir(t *testing.T) {
	d, err := ResolveDir(`C:\x\cfg`)
	if err != nil || d != `C:\x\cfg` {
		t.Fatalf("flag dir: %q %v", d, err)
	}
	rel, _ := ResolveDir("rel")
	if !filepath.IsAbs(rel) {
		t.Fatalf("relative flag dir not made absolute: %q", rel)
	}
	t.Setenv("USERPROFILE", `C:\Users\someone`)
	d, err = ResolveDir("")
	if err != nil || d != `C:\Users\someone\.config\infer-hub` {
		t.Fatalf("default dir: %q %v", d, err)
	}
}

func TestOpenCreatesDir(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "a", "b")
	if _, err := Open(dir); err != nil {
		t.Fatal(err)
	}
	if info, err := os.Stat(dir); err != nil || !info.IsDir() {
		t.Fatalf("dir not created: %v", err)
	}
}

func TestSettingsDefaultsWhenMissing(t *testing.T) {
	s := newStore(t)
	st, err := s.Settings()
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(st, DefaultSettings()) {
		t.Fatalf("got %+v", st)
	}
}

func TestSettingsPartialFileKeepsDefaults(t *testing.T) {
	s := newStore(t)
	writeFile(t, s.settingsPath(), "\xef\xbb\xbf"+`{"proxyPort": 9000, "modelsDir": "C:\\m"}`)
	st, err := s.Settings()
	if err != nil {
		t.Fatal(err)
	}
	want := DefaultSettings()
	want.ProxyPort = 9000
	want.ModelsDir = `C:\m`
	if !reflect.DeepEqual(st, want) {
		t.Fatalf("got %+v want %+v", st, want)
	}
}

func TestSettingsRoundTrip(t *testing.T) {
	s := newStore(t)
	st := DefaultSettings()
	st.NinferServe = `C:\n\ninfer-serve.exe`
	st.ModelsDir = `C:\n\models`
	st.LastProfileID = "p1"
	st.AutostartProxy = false
	st.FailuresKeep = 0
	if err := s.SaveSettings(st); err != nil {
		t.Fatal(err)
	}
	got, err := s.Settings()
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, st) {
		t.Fatalf("got %+v want %+v", got, st)
	}
	var raw map[string]any
	b, _ := os.ReadFile(s.settingsPath())
	if err := json.Unmarshal(b, &raw); err != nil || raw["schema"] != float64(Schema) {
		t.Fatalf("schema not written: %s", b)
	}
	entries, _ := os.ReadDir(s.Dir)
	for _, e := range entries {
		if strings.HasSuffix(e.Name(), ".tmp") {
			t.Fatalf("temp file left behind: %s", e.Name())
		}
	}
}

func TestUpdateSettings(t *testing.T) {
	s := newStore(t)
	st, err := s.UpdateSettings(func(st *Settings) { st.UIPort = 9100 })
	if err != nil || st.UIPort != 9100 {
		t.Fatalf("%+v %v", st, err)
	}
	if _, err := s.UpdateSettings(func(st *Settings) { st.UIPort = st.ProxyPort }); err == nil {
		t.Fatal("duplicate port accepted")
	}
	got, _ := s.Settings()
	if got.UIPort != 9100 {
		t.Fatalf("failed update was written: %+v", got)
	}
}

func TestSettingsValidate(t *testing.T) {
	cases := map[string]func(*Settings){
		"uiPort must be":           func(s *Settings) { s.UIPort = 0 },
		"serverPort must be":       func(s *Settings) { s.ServerPort = 70000 },
		"must differ":              func(s *Settings) { s.ServerPort = s.ProxyPort },
		"startupTimeoutSec":        func(s *Settings) { s.StartupTimeoutSec = 0 },
		"failuresKeep":             func(s *Settings) { s.FailuresKeep = -1 },
		"ninferServe must be an":   func(s *Settings) { s.NinferServe = `rel\ninfer-serve.exe` },
		"modelsDir must be an abs": func(s *Settings) { s.ModelsDir = "models" },
	}
	for want, mod := range cases {
		st := DefaultSettings()
		mod(&st)
		err := st.Validate()
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s: got %v", want, err)
		}
	}
	if err := DefaultSettings().Validate(); err != nil {
		t.Fatal(err)
	}
}

func TestSchemaChecks(t *testing.T) {
	s := newStore(t)
	writeFile(t, s.settingsPath(), `{"schema": 2}`)
	if _, err := s.Settings(); err == nil || !strings.Contains(err.Error(), "newer") {
		t.Fatalf("newer settings schema: %v", err)
	}
	writeFile(t, s.profilesPath(), `{"schema": 99, "profiles": []}`)
	if _, err := s.Profiles(); err == nil || !strings.Contains(err.Error(), "newer") {
		t.Fatalf("newer profiles schema: %v", err)
	}
	writeFile(t, s.profilesPath(), `{"profiles": [{"id": "a", "model": "m.ninfer"}]}`)
	if ps, err := s.Profiles(); err != nil || len(ps) != 1 {
		t.Fatalf("missing schema: %v %v", ps, err)
	}
}

func TestInvalidJSON(t *testing.T) {
	s := newStore(t)
	writeFile(t, s.settingsPath(), `{`)
	if _, err := s.Settings(); err == nil || !strings.Contains(err.Error(), "settings.json") {
		t.Fatalf("got %v", err)
	}
	writeFile(t, s.profilesPath(), `[1]`)
	if _, err := s.Profiles(); err == nil || !strings.Contains(err.Error(), "profiles.json") {
		t.Fatalf("got %v", err)
	}
}

func TestProfileDefaultsOnLoad(t *testing.T) {
	s := newStore(t)
	writeFile(t, s.profilesPath(), `{"schema":1,"profiles":[
		{"id":"a","model":"m.ninfer"},
		{"id":"b","model":"m.ninfer","source":"tuner","contextStepDown":{"step":4096},
		 "strictTools":{"only":["edit"]},"options":{"max-context":81920,"spec":"dspark","x":1.5,"y":false}}]}`)
	ps, err := s.Profiles()
	if err != nil {
		t.Fatal(err)
	}
	a := ps[0]
	if a.Name != "a" || a.Source != SourceUser || a.Options == nil || a.StrictTools.Only == nil ||
		a.ContextStepDown != (StepDown{true, 8192, 16384}) || !a.StrictTools.Enabled || a.Measured != nil {
		t.Fatalf("defaults: %+v", a)
	}
	b := ps[1]
	if b.ContextStepDown != (StepDown{true, 4096, 16384}) || !b.StrictTools.Enabled || b.Source != SourceTuner {
		t.Fatalf("partial nested: %+v", b)
	}
	if b.Options["max-context"] != json.Number("81920") || b.Options["x"] != json.Number("1.5") || b.Options["y"] != false {
		t.Fatalf("options: %#v", b.Options)
	}
}

func TestProfileCRUD(t *testing.T) {
	s := newStore(t)
	if ps, err := s.Profiles(); err != nil || len(ps) != 0 || ps == nil {
		t.Fatalf("empty: %v %v", ps, err)
	}
	p := NewProfile("p1", "m.ninfer")
	p.Options["max-context"] = 81920
	p.Measured = &Measured{GPU: "RTX", MaxContext: 90112, DecodeTokS: 159.5, Vision: "overlay"}
	if err := s.PutProfile(p); err != nil {
		t.Fatal(err)
	}
	if err := s.PutProfile(NewProfile("p2", "n.ninfer")); err != nil {
		t.Fatal(err)
	}
	got, err := s.Profile("p1")
	if err != nil || got.Options["max-context"] != json.Number("81920") || got.Measured.MaxContext != 90112 ||
		got.Measured.Vision != "overlay" {
		t.Fatalf("get: %+v %v", got, err)
	}
	p.Name = "renamed"
	if err := s.PutProfile(p); err != nil {
		t.Fatal(err)
	}
	ps, _ := s.Profiles()
	if len(ps) != 2 || ps[0].Name != "renamed" || ps[1].ID != "p2" {
		t.Fatalf("replace keeps order: %+v", ps)
	}
	if err := s.DeleteProfile("p1"); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Profile("p1"); !errors.Is(err, ErrNotFound) {
		t.Fatalf("after delete: %v", err)
	}
	if err := s.DeleteProfile("p1"); !errors.Is(err, ErrNotFound) {
		t.Fatalf("delete missing: %v", err)
	}
}

func TestProfileFavorite(t *testing.T) {
	s := newStore(t)
	writeFile(t, s.profilesPath(), `{"schema":1,"profiles":[
		{"id":"a","model":"a.ninfer","notes":"keep"},
		{"id":"b","model":"b.ninfer","favorite":true},
		{"id":"c","model":"c.ninfer"}]}`)
	ps, err := s.Profiles()
	if err != nil || ps[0].Favorite || !ps[1].Favorite || ps[2].Favorite {
		t.Fatalf("load: %+v %v", ps, err)
	}
	p, err := s.SetFavorite("a", true)
	if err != nil || !p.Favorite || p.Notes != "keep" {
		t.Fatalf("set: %+v %v", p, err)
	}
	if _, err := s.SetFavorite("b", false); err != nil {
		t.Fatal(err)
	}
	ps, _ = s.Profiles()
	if len(ps) != 3 || ps[0].ID != "a" || ps[1].ID != "b" || ps[2].ID != "c" ||
		!ps[0].Favorite || ps[1].Favorite || ps[0].Notes != "keep" {
		t.Fatalf("order and fields kept: %+v", ps)
	}
	b, _ := os.ReadFile(s.profilesPath())
	if strings.Count(string(b), `"favorite"`) != 1 {
		t.Fatalf("false is omitted from the file: %s", b)
	}
	if _, err := s.SetFavorite("nope", true); !errors.Is(err, ErrNotFound) {
		t.Fatalf("missing: %v", err)
	}
}

func TestProfilePricing(t *testing.T) {
	s := newStore(t)
	cached := 0.025
	p := NewProfile("p", "m.ninfer")
	p.Pricing = &Pricing{InPerMTok: 0.25, CachedInPerMTok: &cached, OutPerMTok: 2}
	if err := s.PutProfile(p); err != nil {
		t.Fatal(err)
	}
	q := NewProfile("q", "m.ninfer") // no pricing
	q.Pricing = &Pricing{InPerMTok: 1, OutPerMTok: 0}
	if err := s.PutProfile(q); err != nil {
		t.Fatal(err)
	}
	if err := s.PutProfile(NewProfile("r", "m.ninfer")); err != nil {
		t.Fatal(err)
	}
	ps, _ := s.Profiles()
	if pr := ps[0].Pricing; pr == nil || pr.InPerMTok != 0.25 || pr.OutPerMTok != 2 || pr.CachedInPerMTok == nil || *pr.CachedInPerMTok != 0.025 {
		t.Fatalf("round-trip: %+v", ps[0].Pricing)
	}
	if pr := ps[1].Pricing; pr == nil || pr.CachedInPerMTok != nil || pr.InPerMTok != 1 {
		t.Fatalf("no cached price: %+v", pr)
	}
	if ps[2].Pricing != nil {
		t.Fatalf("absent pricing: %+v", ps[2].Pricing)
	}
	b, _ := os.ReadFile(s.profilesPath())
	if strings.Count(string(b), `"pricing"`) != 2 || strings.Count(string(b), `"cachedInPerMTok"`) != 1 {
		t.Fatalf("file: %s", b)
	}
	neg := -0.1
	for _, bad := range []Pricing{{InPerMTok: -1}, {OutPerMTok: -2}, {CachedInPerMTok: &neg}, {InPerMTok: math.NaN()}, {OutPerMTok: math.Inf(1)}} {
		p := NewProfile("bad", "m.ninfer")
		p.Pricing = &bad
		if err := p.Validate(); err == nil || !strings.Contains(err.Error(), "pricing") {
			t.Fatalf("%+v: %v", bad, err)
		}
	}
}

func TestProfileValidate(t *testing.T) {
	bad := map[string]func(*Profile){
		"id must match":         func(p *Profile) { p.ID = "../evil" },
		"id must match ":        func(p *Profile) { p.ID = "Upper" },
		"id must match  ":       func(p *Profile) { p.ID = "a..b" },
		"id must not end in":    func(p *Profile) { p.ID = "x.totals" },
		"model is required":     func(p *Profile) { p.Model = " " },
		"source must be":        func(p *Profile) { p.Source = "ini" },
		"contextStepDown.step":  func(p *Profile) { p.ContextStepDown.Step = 0 },
		"contextStepDown.min":   func(p *Profile) { p.ContextStepDown.Min = -1 },
		"strictTools.only must": func(p *Profile) { p.StrictTools.Only = []string{""} },
	}
	s := newStore(t)
	for want, mod := range bad {
		p := NewProfile("ok", "m.ninfer")
		mod(&p)
		err := s.PutProfile(p)
		if err == nil || !strings.Contains(err.Error(), strings.TrimSpace(want)) {
			t.Errorf("%q: got %v", want, err)
		}
	}
	if ps, _ := s.Profiles(); len(ps) != 0 {
		t.Fatalf("invalid profile stored: %+v", ps)
	}
}

func TestModelPath(t *testing.T) {
	p := NewProfile("a", "m.ninfer")
	if got := p.ModelPath(`C:\models`); got != `C:\models\m.ninfer` {
		t.Fatal(got)
	}
	p.Model = `D:\other\x.ninfer`
	if got := p.ModelPath(`C:\models`); got != `D:\other\x.ninfer` {
		t.Fatal(got)
	}
}

func TestLaunchPaths(t *testing.T) {
	s := &Store{Dir: `C:\cfg`}
	if s.LaunchPath("p1") != `C:\cfg\launch\p1.ini` || s.FailuresDir() != `C:\cfg\failures` {
		t.Fatal(s.LaunchPath("p1"), s.FailuresDir())
	}
}

// measured.vision (Stage 13.5): absent in records from before it (= vision off), omitted when off.
func TestMeasuredVisionCompat(t *testing.T) {
	s := newStore(t)
	writeFile(t, filepath.Join(s.Dir, "profiles.json"), `{"schema":1,"profiles":[{"id":"old","model":"m.ninfer","options":{},`+
		`"measured":{"gpu":"RTX","maxContext":172032,"freeAfterStartMiB":500,"decodeTokS":100,"at":"2026-11-01T00:00:00Z"}}]}`)
	p, err := s.Profile("old")
	if err != nil || p.Measured == nil || p.Measured.Vision != "" || p.Measured.MaxContext != 172032 {
		t.Fatalf("%+v %v", p, err)
	}
	if err := s.PutProfile(p); err != nil {
		t.Fatal(err)
	}
	b, _ := os.ReadFile(filepath.Join(s.Dir, "profiles.json"))
	if strings.Contains(string(b), `"vision"`) {
		t.Fatalf("vision off must be omitted: %s", b)
	}
}
