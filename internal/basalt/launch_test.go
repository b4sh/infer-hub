package basalt

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"infer-hub/internal/config"
	"infer-hub/internal/launch"
	"infer-hub/internal/memopts"
)

func qwenProfile(t *testing.T) (*config.Profile, string) {
	t.Helper()
	dir := t.TempDir()
	writePack(t, filepath.Join(dir, "Pack", "q.basalt"), "Qwen4-35B-A3B", "qwen4exp")
	p := config.DefaultProfile("q-default", `Pack\q.basalt`)
	Models{}.ApplyDefaults(&p, dir, nil)
	return &p, dir
}

// The default profile renders to the §3.4 document; entry and engine options are split.
func TestBuildJSON(t *testing.T) {
	p, dir := qwenProfile(t)
	l, err := Build(launch.Input{Profile: p, ModelsDir: dir, Port: 8090})
	if err != nil {
		t.Fatal(err)
	}
	model := filepath.Join(dir, "Pack", "q.basalt")
	mj, _ := json.Marshal(model)
	want := `{
  "version": 2,
  "models": [
    {
      "kv": "int8",
      "max-running": 1,
      "model": ` + string(mj) + `
    }
  ],
  "engine": {
    "checkpoint-pool-mib": 1024,
    "max-context": 32768,
    "ram-reserve-mib": 3072
  },
  "server": {
    "port": 8090
  }
}
`
	if l.Ini != want {
		t.Fatalf("json:\n%s\nwant:\n%s", l.Ini, want)
	}
	if l.ModelPath != model || len(l.Options) != 5 {
		t.Fatalf("launch %+v", l)
	}
}

// Overrides replace options (the supervisor sets max-context); nil removes one.
func TestBuildOverrides(t *testing.T) {
	p, dir := qwenProfile(t)
	l, err := Build(launch.Input{Profile: p, ModelsDir: dir, Port: 1,
		Overrides: map[string]any{"max-context": 65536, "kv": nil}})
	if err != nil {
		t.Fatal(err)
	}
	var doc struct {
		Models []map[string]any
		Engine map[string]any
	}
	if err := json.Unmarshal([]byte(l.Ini), &doc); err != nil {
		t.Fatal(err)
	}
	if doc.Engine["max-context"] != 65536.0 || doc.Models[0]["kv"] != nil || p.Options["kv"] != "int8" {
		t.Fatalf("%s", l.Ini)
	}
}

func TestWrite(t *testing.T) {
	p, dir := qwenProfile(t)
	path := filepath.Join(dir, "launch", "q-default.json")
	os.MkdirAll(filepath.Dir(path), 0o755)
	l, err := Write(launch.Input{Profile: p, ModelsDir: dir, Port: 8090}, path)
	if err != nil {
		t.Fatal(err)
	}
	if b, _ := os.ReadFile(path); string(b) != l.Ini {
		t.Fatal("file differs")
	}
	if _, err := Write(launch.Input{Profile: p, ModelsDir: dir}, filepath.Join(dir, "bad.json")); err == nil {
		t.Fatal("no port accepted")
	}
	if _, err := os.Stat(filepath.Join(dir, "bad.json")); err == nil {
		t.Fatal("invalid launch file written")
	}
}

func problems(t *testing.T, err error) []string {
	t.Helper()
	var le *launch.Error
	if !errors.As(err, &le) {
		t.Fatalf("not a launch.Error: %v", err)
	}
	return le.Problems
}

// Each validation error, by Validate and by Build.
func TestValidationErrors(t *testing.T) {
	for _, c := range []struct {
		name string
		opts map[string]any
		want string
	}{
		{"port", map[string]any{"port": 8080}, `option "port" is set by the launcher`},
		{"host", map[string]any{"host": "0.0.0.0"}, `option "host" is set by the launcher`},
		{"model", map[string]any{"model": "x.basalt"}, `option "model" comes from the profile's model field`},
		{"python", map[string]any{"python": "p.exe"}, `option "python"`},
		{"unknown", map[string]any{"route-prior": 1}, `unknown Basalt option "route-prior"`},
		{"name", map[string]any{"Max_Context": 1}, `invalid option name "Max_Context"`},
		{"kv family", map[string]any{"kv": "fp8"}, "kv must be one of fp16, int8, q4_0, nvfp4, k8v4, k8v5"},
		{"kv type", map[string]any{"kv": 8}, "kv must be one of"},
		{"running high", map[string]any{"max-running": 65}, "max-running must be 1..64"},
		{"running low", map[string]any{"max-running": 0}, "max-running must be 1..64"},
		{"int", map[string]any{"max-context": 1.5}, "max-context must be an integer"},
		{"type", map[string]any{"max-context": "big"}, "max-context must be a number"},
		{"negative", map[string]any{"ram-reserve-mib": json.Number("-1")}, "ram-reserve-mib must be >= 0"},
	} {
		t.Run(c.name, func(t *testing.T) {
			p, dir := qwenProfile(t)
			for k, v := range c.opts {
				p.Options[k] = v
			}
			probs := problems(t, Validate(p, dir))
			if len(probs) != 1 || !strings.Contains(probs[0], c.want) {
				t.Fatalf("validate: %q, want %q", probs, c.want)
			}
			_, err := Build(launch.Input{Profile: p, ModelsDir: dir, Port: 8090})
			if probs := problems(t, err); len(probs) != 1 || !strings.Contains(probs[0], c.want) {
				t.Fatalf("build: %q", probs)
			}
		})
	}
}

func TestBuildPathAndPort(t *testing.T) {
	p, dir := qwenProfile(t)
	probs := problems(t, func() error { _, err := Build(launch.Input{Profile: p, Port: 0}); return err }())
	if len(probs) != 2 || !strings.Contains(probs[0], "not absolute") || !strings.Contains(probs[1], "server port") {
		t.Fatalf("%q", probs)
	}
	if _, err := Build(launch.Input{Profile: p, ModelsDir: dir, Port: 70000}); err == nil {
		t.Fatal("port 70000 accepted")
	}
	bad := *p
	bad.ID = ""
	if _, err := Build(launch.Input{Profile: &bad, ModelsDir: dir, Port: 1}); err == nil {
		t.Fatal("profile without id accepted")
	}
}

// kv follows the family; an unknown family (unreadable header) gets the union.
func TestCatalogFamilies(t *testing.T) {
	kv := func(fam string) string {
		for _, e := range Catalog(fam) {
			if e.Key == "kv" {
				return strings.Join(e.Values, ",")
			}
		}
		return ""
	}
	if kv("inkling2") != "fp16,fp8,int8,nvfp4" || kv("gemma4") != "fp16,fp8" || kv("") != strings.Join(KVAll, ",") {
		t.Fatal(kv("inkling2"), kv("gemma4"), kv(""))
	}
	for _, e := range Catalog("qwen4exp") {
		if e.Scope != ScopeEntry && e.Scope != ScopeEngine {
			t.Fatalf("%s has no scope", e.Key)
		}
	}
	// An unreadable pack still validates against the generic lists.
	dir := t.TempDir()
	os.WriteFile(filepath.Join(dir, "x.basalt"), []byte("junk"), 0o644)
	p := config.DefaultProfile("x-default", "x.basalt")
	Models{}.ApplyDefaults(&p, dir, nil)
	p.Options["kv"] = "fp8"
	if err := Validate(&p, dir); err != nil {
		t.Fatal(err)
	}
}

func TestArgvAndDir(t *testing.T) {
	exe := `C:\LocalAI\basalt-src\bin\basalt.exe`
	got := strings.Join(Argv(exe, `C:\cfg\launch\q.json`, ""), " ")
	if got != exe+` serve --config C:\cfg\launch\q.json` {
		t.Fatal(got)
	}
	got = strings.Join(Argv(exe, "q.json", `C:\py\python.exe`), " ")
	if got != exe+` serve --config q.json --python C:\py\python.exe` || strings.Contains(got, "--port") {
		t.Fatal(got)
	}
	if Dir(exe) != `C:\LocalAI\basalt-src` {
		t.Fatal(Dir(exe))
	}
}

func catalogKeys(fam string) map[string]memopts.Entry {
	m := map[string]memopts.Entry{}
	for _, e := range Catalog(fam) {
		m[e.Key] = e
	}
	return m
}

// Stage 21.6: the full catalog, its entry/engine split, family lists and ranges.
func TestCatalogFull(t *testing.T) {
	q := catalogKeys("qwen4exp")
	wantScope := map[string]string{
		"max-context": ScopeEngine, "ram-reserve-mib": ScopeEngine, "checkpoint-pool-mib": ScopeEngine,
		"resident-budget-gib": ScopeEngine, "vram-reserve-mib": ScopeEngine,
		"kv": ScopeEntry, "max-running": ScopeEntry, "spec": ScopeEntry, "drafter": ScopeEntry, "vision": ScopeEntry,
		"reasoning-effort": ScopeEntry,
	}
	if len(q) != len(wantScope) {
		t.Fatalf("qwen4exp catalog has %d entries, want %d", len(q), len(wantScope))
	}
	for k, s := range wantScope {
		if q[k].Scope != s {
			t.Errorf("%s scope %q, want %q", k, q[k].Scope, s)
		}
	}
	if v := strings.Join(q["kv"].Values, ","); v != "fp16,int8,q4_0,nvfp4,k8v4,k8v5" {
		t.Error("kv", v)
	}
	if v := strings.Join(q["drafter"].Values, ","); v != "mtp,dflash2" {
		t.Error("drafter", v)
	}
	if v := strings.Join(q["vision"].Values, ","); v != "dynamic,off" {
		t.Error("vision", v)
	}
	if *q["vram-reserve-mib"].Min != 256 || *q["spec"].Min != 0 || *q["max-running"].Min != 1 || *q["max-running"].Max != 64 {
		t.Error("ranges")
	}
	for _, fam := range []string{"inkling2", "gemma4", ""} {
		c := catalogKeys(fam)
		if _, ok := c["drafter"]; ok || len(c) != len(wantScope)-1 {
			t.Errorf("%q: %d entries, drafter offered: %v", fam, len(c), ok)
		}
	}
	for _, k := range []string{"route-prior", "route-tail-skip", "relaxed-drafting", "suffix-draft", "prompt-cache-root"} {
		if _, ok := q[k]; ok {
			t.Errorf("%s offered", k)
		}
	}
	// Catalog returns copies: changing one does not change the next.
	q2 := Catalog("qwen4exp")
	for i := range q2 {
		if q2[i].Key == "vision" {
			q2[i].Values[0] = "x"
		}
	}
	if catalogKeys("qwen4exp")["vision"].Values[0] != "dynamic" {
		t.Fatal("catalog shared")
	}
}

func TestCatalogValues(t *testing.T) {
	for _, c := range []struct {
		name string
		opts map[string]any
		want string // "" = valid
	}{
		{"all valid", map[string]any{"resident-budget-gib": 10, "vram-reserve-mib": 256, "spec": 0,
			"drafter": "dflash2", "vision": "dynamic", "max-running": 64}, ""},
		{"budget float", map[string]any{"resident-budget-gib": 10.5}, ""},
		{"budget zero", map[string]any{"resident-budget-gib": 0}, "resident-budget-gib must be >= 0.001"},
		{"vram low", map[string]any{"vram-reserve-mib": 255}, "vram-reserve-mib must be >= 256"},
		{"spec negative", map[string]any{"spec": -1}, "spec must be >= 0"},
		{"drafter bad", map[string]any{"drafter": "dflash"}, "drafter must be one of mtp, dflash2"},
		{"vision bool", map[string]any{"vision": true}, "vision must be one of dynamic, off"},
		{"vision cpu", map[string]any{"vision": "cpu"}, "vision must be one of dynamic, off"},
		{"lossy", map[string]any{"relaxed-drafting": true}, `unknown Basalt option "relaxed-drafting"`},
		{"unchecked", map[string]any{"suffix-draft": 4}, `unknown Basalt option "suffix-draft"`},
	} {
		probs := ValidateOptions(c.opts, "qwen4exp")
		if c.want == "" && len(probs) != 0 || c.want != "" && (len(probs) != 1 || !strings.Contains(probs[0], c.want)) {
			t.Errorf("%s: %q, want %q", c.name, probs, c.want)
		}
	}
	if probs := ValidateOptions(map[string]any{"drafter": "mtp"}, "inkling2"); len(probs) != 1 || probs[0] != "drafter is only for qwen4exp models" {
		t.Errorf("drafter on inkling2: %q", probs)
	}
}

// Stage 32: reasoning-effort per family, written to the model entry, absent when unset.
func TestReasoningEffort(t *testing.T) {
	all := "none,low,medium,high,xhigh,max"
	for fam, want := range map[string]string{"qwen4exp": "none,low,high,xhigh", "inkling2": all, "gemma4": all, "": all} {
		e := catalogKeys(fam)["reasoning-effort"]
		if got := strings.Join(e.Values, ","); got != want || !e.Lossy {
			t.Errorf("%q: %s lossy %v, want %s", fam, got, e.Lossy, want)
		}
		for _, v := range e.Values {
			if probs := ValidateOptions(map[string]any{"reasoning-effort": v}, fam); len(probs) != 0 {
				t.Errorf("%q %s: %q", fam, v, probs)
			}
		}
	}
	for _, v := range []any{"medium", "max", "minimal", "XHIGH", true} {
		if probs := ValidateOptions(map[string]any{"reasoning-effort": v}, "qwen4exp"); len(probs) != 1 || !strings.Contains(probs[0], "reasoning-effort must be one of none, low, high, xhigh") {
			t.Errorf("%v: %q", v, probs)
		}
	}
	p, dir := qwenProfile(t)
	for _, v := range []any{nil, "xhigh"} {
		delete(p.Options, "reasoning-effort")
		if v != nil {
			p.Options["reasoning-effort"] = v
		}
		l, err := Build(launch.Input{Profile: p, ModelsDir: dir, Port: 8090})
		if err != nil {
			t.Fatal(err)
		}
		var doc struct {
			Models []map[string]any
			Engine map[string]any
		}
		if err := json.Unmarshal([]byte(l.Ini), &doc); err != nil {
			t.Fatal(err)
		}
		_, inEngine := doc.Engine["reasoning-effort"]
		if got, ok := doc.Models[0]["reasoning-effort"]; got != v || ok != (v != nil) || inEngine {
			t.Errorf("%v: %s", v, l.Ini)
		}
	}
}

// Entry options go in models[0], engine options in "engine".
func TestBuildSplitFull(t *testing.T) {
	p, dir := qwenProfile(t)
	p.Options = map[string]any{"spec": 3, "drafter": "mtp", "vision": "off", "resident-budget-gib": 10, "vram-reserve-mib": 512}
	l, err := Build(launch.Input{Profile: p, ModelsDir: dir, Port: 8090})
	if err != nil {
		t.Fatal(err)
	}
	var doc struct {
		Models []map[string]any
		Engine map[string]any
	}
	if err := json.Unmarshal([]byte(l.Ini), &doc); err != nil {
		t.Fatal(err)
	}
	m, e := doc.Models[0], doc.Engine
	if m["spec"] != 3.0 || m["drafter"] != "mtp" || m["vision"] != "off" || e["resident-budget-gib"] != 10.0 || e["vram-reserve-mib"] != 512.0 ||
		len(m) != 4 || len(e) != 2 {
		t.Fatalf("models[0] %v engine %v", m, e)
	}
}
