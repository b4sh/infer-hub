package basalt

import (
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"reflect"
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

type launchDoc struct {
	Models []map[string]any
	Engine map[string]any
	Server map[string]any
}

func build(t *testing.T, p *config.Profile, dir string) launchDoc {
	t.Helper()
	l, err := Build(launch.Input{Profile: p, ModelsDir: dir, Port: 8090})
	if err != nil {
		t.Fatal(err)
	}
	var d launchDoc
	if err := json.Unmarshal([]byte(l.Ini), &d); err != nil {
		t.Fatal(err)
	}
	return d
}

// §3.6: errors are only reserved names and what the launch JSON cannot hold; by Validate and
// by Build.
func TestValidationErrors(t *testing.T) {
	for _, c := range []struct {
		name string
		opts map[string]any
		want string
	}{
		{"port", map[string]any{"port": 8080}, `option "port" is set by the launcher`},
		{"server.port", map[string]any{"server.port": 8080}, `option "port" is set by the launcher`},
		{"host", map[string]any{"host": "0.0.0.0"}, `option "host" is set by the launcher`},
		{"--Host", map[string]any{"--Host": "0.0.0.0"}, `option "host" is set by the launcher`},
		{"Server.--HOST", map[string]any{"Server.--HOST": "0.0.0.0"}, `option "host" is set by the launcher`},
		{"model", map[string]any{"model": "x.basalt"}, `option "model" comes from the profile's model field`},
		{"entry.model", map[string]any{"entry.model": "x.basalt"}, `option "model" comes from the profile's model field`},
		{"config", map[string]any{"config": "x"}, `option "config"`},
		{"python", map[string]any{"python": "p.exe"}, `option "python"`},
		{"name", map[string]any{"max context": 1}, `invalid option name "max context"`},
		{"empty name", map[string]any{" ": 1}, `invalid option name " "`},
		{"empty after prefix", map[string]any{"engine.": 1}, `invalid option name "engine."`},
		{"other prefix", map[string]any{"models.x": 1}, `invalid option name "models.x"`},
		{"twice", map[string]any{"ple-io": "ram", "--PLE_IO": "direct"}, `options "--PLE_IO" and "ple-io" are the same option "ple-io"`},
		{"twice in two sections", map[string]any{"engine.ple-io": "ram", "ple-io": "direct"}, "are the same option"},
		{"empty", map[string]any{"ple-io": ""}, "ple-io must not be empty"},
		{"lines", map[string]any{"ple-io": "a\nb"}, "ple-io must be a single line"},
		{"list", map[string]any{"gpu": []any{0, 1}}, "gpu must be a string, number or boolean"},
		{"null", map[string]any{"gpu": nil}, "gpu must be a string, number or boolean"},
		{"number", map[string]any{"spec": math.NaN()}, "spec must be a finite number"},
	} {
		t.Run(c.name, func(t *testing.T) {
			p, dir := qwenProfile(t)
			for k, v := range c.opts {
				p.Options[k] = v
			}
			probs := problems(t, Validate(p))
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

// Former catalog errors are warnings; the launch JSON holds the option as given, in its section.
func TestWarnings(t *testing.T) {
	for _, c := range []struct {
		key     string
		v       any
		section string
		want    string
	}{
		{"route-prior", 1.0, ScopeEntry, `unknown Basalt option "route-prior": written to the model entry`},
		{"kv", "fp8", ScopeEntry, "kv must be one of fp16, int8, q4_0, nvfp4, k8v4, k8v5"},
		{"kv", 8.0, ScopeEntry, "kv must be one of"},
		{"max-running", 65.0, ScopeEntry, "max-running must be 1..64"},
		{"max-running", 0.0, ScopeEntry, "max-running must be 1..64"},
		{"max-context", 1.5, ScopeEngine, "max-context must be an integer"},
		{"max-context", "big", ScopeEngine, "max-context must be a number"},
		{"ram-reserve-mib", -1.0, ScopeEngine, "ram-reserve-mib must be >= 0"},
	} {
		p, dir := qwenProfile(t)
		p.Options[c.key] = c.v
		if err := Validate(p); err != nil {
			t.Errorf("%s: refused: %v", c.key, err)
		}
		if w := Warnings(p.Options, "qwen4exp"); len(w) != 1 || !strings.Contains(w[0], c.want) {
			t.Errorf("%s: warnings %q, want %q", c.key, w, c.want)
		}
		d := build(t, p, dir)
		got := map[string]map[string]any{ScopeEntry: d.Models[0], ScopeEngine: d.Engine}[c.section]
		if got[c.key] != c.v {
			t.Errorf("%s: not in %s as given: %+v", c.key, c.section, d)
		}
	}
	// options with errors are left out
	if w := Warnings(map[string]any{"port": 1, "x": "", "kv": "int8"}, "qwen4exp"); len(w) != 0 {
		t.Error(w)
	}
}

// Section prefixes and name normalization (§3.6).
func TestSections(t *testing.T) {
	p, dir := qwenProfile(t)
	p.Options = map[string]any{"--PLE_IO": "direct", "engine.ple-inflight": 64, "server.Debug": true,
		"entry.max-context": 4096, "engine.KV": "int8", "drafter": "mtp"}
	d := build(t, p, dir)
	m := d.Models[0]
	delete(m, "model")
	if !reflect.DeepEqual(m, map[string]any{"ple-io": "direct", "max-context": 4096.0, "drafter": "mtp"}) ||
		!reflect.DeepEqual(d.Engine, map[string]any{"ple-inflight": 64.0, "kv": "int8"}) ||
		!reflect.DeepEqual(d.Server, map[string]any{"port": 8090.0, "debug": true}) {
		t.Fatalf("%+v", d)
	}
	w := strings.Join(Warnings(p.Options, "qwen4exp"), "\n")
	if strings.Count(w, "\n") != 1 || !strings.Contains(w, `"ple-inflight": written to "engine", where Basalt skips`) ||
		!strings.Contains(w, `"debug": written to "server"`) {
		t.Fatal(w)
	}
	// stored names: a prefix that names the catalog's own section is dropped, others stay
	got := NormalizeKeys(map[string]any{"Engine.Max_Context": 1, "entry.ple-inflight": 2, "--server.debug": 3, "entry.kv": 4, "bad name": 5})
	if !reflect.DeepEqual(got, map[string]any{"max-context": 1, "entry.ple-inflight": 2, "server.debug": 3, "kv": 4, "bad name": 5}) {
		t.Fatal(got)
	}
	if b := BareNames(map[string]any{"engine.spec": 0, "kv": "int8"}); !reflect.DeepEqual(b, map[string]any{"spec": 0, "kv": "int8"}) {
		t.Fatal(b)
	}
	// a catalog option in "server" is refused by Basalt; "engine" and the entry both take it
	for k, want := range map[string]string{
		"server.max-running":    `max-running is not a server option: Basalt refuses it in "server"; use max-running`,
		"server.max-context":    `max-context is not a server option: Basalt refuses it in "server"; use max-context`,
		"engine.max-running":    "",
		"entry.ram-reserve-mib": "",
	} {
		if w := strings.Join(Warnings(map[string]any{k: 2}, "qwen4exp"), "\n"); w != want {
			t.Errorf("%s: warnings %q, want %q", k, w, want)
		}
	}
	// a catalog option of another family still goes where the catalog says
	p.Options = map[string]any{"drafter": "mtp"}
	if w := Warnings(p.Options, "inkling2"); len(w) != 1 || w[0] != "drafter is only for qwen4exp models" || SectionOf("drafter") != ScopeEntry {
		t.Fatal(w)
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
	if err := Validate(&p); err != nil {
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
		"temperature":      ScopeEntry, "top-p": ScopeEntry, "top-k": ScopeEntry, "min-p": ScopeEntry,
		"presence-penalty": ScopeEntry, "frequency-penalty": ScopeEntry, "repetition-penalty": ScopeEntry,
		"penalty-last-n": ScopeEntry, "seed": ScopeEntry,
		"kv-resident": ScopeEntry, "ple-io": ScopeEntry, "conversation-cache-mib": ScopeEntry, "conversation-cache-disk-mib": ScopeEntry,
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
		if _, ok := c["drafter"]; ok || len(c) != len(wantScope)-3 {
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
		probs := Warnings(c.opts, "qwen4exp")
		if c.want == "" && len(probs) != 0 || c.want != "" && (len(probs) != 1 || !strings.Contains(probs[0], c.want)) {
			t.Errorf("%s: %q, want %q", c.name, probs, c.want)
		}
	}
	if probs := Warnings(map[string]any{"drafter": "mtp"}, "inkling2"); len(probs) != 1 || probs[0] != "drafter is only for qwen4exp models" {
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
			if probs := Warnings(map[string]any{"reasoning-effort": v}, fam); len(probs) != 0 {
				t.Errorf("%q %s: %q", fam, v, probs)
			}
		}
	}
	for _, v := range []any{"medium", "max", "minimal", "XHIGH", true} {
		if probs := Warnings(map[string]any{"reasoning-effort": v}, "qwen4exp"); len(probs) != 1 || !strings.Contains(probs[0], "reasoning-effort must be one of none, low, high, xhigh") {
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
