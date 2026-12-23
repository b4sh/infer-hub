package ui

import (
	"encoding/json"
	"path/filepath"
	"strings"
	"testing"

	"infer-hub/internal/app"
	"infer-hub/internal/basalt"
)

// Stage 21.9: the API fields the page needs for Basalt: engine (and family) on models,
// profiles and the catalog; a .basalt profile without basaltExe cannot start; the parameter
// assistant refuses Basalt profiles.
func TestBasaltUIAPI(t *testing.T) {
	e := newEnv(t, true)
	models := e.app.Settings().ModelsDir
	rel := filepath.Join("qwen", "Qwen4-35B-A3B.basalt")
	if err := basalt.WriteTestPack(filepath.Join(models, rel), "Qwen4-35B-A3B", "qwen4exp"); err != nil {
		t.Fatal(err)
	}
	var rs app.RescanResult
	e.do(t, "POST", "/api/models/rescan", "{}").json(t, &rs)
	if len(rs.Created) != 1 {
		t.Fatalf("created %v", rs.Created)
	}
	id := rs.Created[0]

	var ms app.ModelsResult
	e.do(t, "GET", "/api/models", "").json(t, &ms)
	got := map[string][2]string{}
	for _, m := range ms.Models {
		got[m.File] = [2]string{m.Engine, m.Family}
	}
	if got[rel] != [2]string{"basalt", "qwen4exp"} || got["m.ninfer"][0] != "ninfer" {
		t.Fatalf("models %v", got)
	}

	// maps: config.Profile's UnmarshalJSON would hide the view's own fields
	var ps []map[string]any
	e.do(t, "GET", "/api/profiles", "").json(t, &ps)
	engines := map[string]any{}
	for _, p := range ps {
		engines[p["model"].(string)] = p["engine"]
	}
	if engines[rel] != "basalt" || engines["m.ninfer"] != "ninfer" {
		t.Fatalf("profiles %v", engines)
	}
	var pv map[string]any
	e.do(t, "GET", "/api/profiles/"+id, "").json(t, &pv)
	if pv["engine"] != "basalt" {
		t.Fatalf("%+v", pv)
	}

	var c app.OptionsCatalog
	e.do(t, "GET", "/api/options/catalog?model="+strings.ReplaceAll(rel, `\`, "%5C"), "").json(t, &c)
	scopes := map[string]string{}
	for _, x := range c.Entries {
		scopes[x.Key] = x.Scope
	}
	if c.Engine != "basalt" || c.Family != "qwen4exp" || scopes["drafter"] != "entry" || scopes["max-context"] != "engine" || scopes["kv"] != "entry" {
		t.Fatalf("%+v", c)
	}
	// Stage 32: reasoning-effort is offered, saves and shows in the launch preview
	if scopes["reasoning-effort"] != "entry" {
		t.Fatalf("no reasoning-effort: %v", scopes)
	}
	for _, x := range []struct {
		effort string
		warn   bool
	}{{"medium", true}, {"xhigh", false}} {
		p, err := e.app.Profile(id)
		if err != nil {
			t.Fatal(err)
		}
		p.Profile.Options["reasoning-effort"] = x.effort
		b, _ := json.Marshal(p.Profile)
		r := e.do(t, "PUT", "/api/profiles/"+id, string(b))
		want(t, r, 200)
		if strings.Contains(string(r.body), "reasoning-effort must be one of") != x.warn {
			t.Fatalf("%s: %s", x.effort, r.body)
		}
	}
	if p, err := e.app.Profile(id); err != nil || p.Profile.Options["reasoning-effort"] != "xhigh" {
		t.Fatalf("saved %+v %v", p, err)
	} else if pv := e.app.Preview(p.Profile); !pv.OK || !strings.Contains(pv.Ini, `"reasoning-effort": "xhigh"`) {
		t.Fatalf("preview %+v", pv)
	}
	e.do(t, "GET", "/api/options/catalog?model=m.ninfer", "").json(t, &c)
	if c.Engine != "ninfer" {
		t.Fatalf("%+v", c)
	}

	r := e.do(t, "POST", "/api/server/start", `{"profileId":"`+id+`"}`)
	want(t, r, 409)
	if !strings.Contains(string(r.body), "set basalt.exe in Settings") {
		t.Fatal(string(r.body))
	}
	r = e.do(t, "POST", "/api/tuner/start", `{"profileId":"`+id+`"}`)
	want(t, r, 400)
	if !strings.Contains(string(r.body), "ninfer profiles only") {
		t.Fatal(string(r.body))
	}
}

// Stage 21.9: the page has the Basalt settings, engine badges, the per-engine editor, the
// Monitor's Basalt tiles and the tuner note.
func TestBasaltUIPage(t *testing.T) {
	e := newEnv(t, false)
	page := string(e.do(t, "GET", "/", "").body)
	for _, s := range []string{
		`id="s-basalt"`, `id="s-basalt-python"`, `id="s-basalt-check"`, "basalt.exe, for *.basalt models",
		`id="editor-engine"`, `id="ctx-hint"`, `id="mem-hint"`, `id="misc-title"`,
		`id="tuner-basalt"`, `id="tuner-body"`, "works with ninfer profiles only",
		`<div class="field ninfer-only"><label for="f-model-id">`, `<div class="field ninfer-only"><label for="f-spec">`,
		`<div class="field ninfer-only"><label for="f-vision-residency">`, `<div class="field stepdown"><label for="f-sd-step">`,
		"No *.ninfer, *.basalt or *.gguf files",
	} {
		if !strings.Contains(page, s) {
			t.Fatalf("index.html has no %q", s)
		}
	}
	if n := strings.Count(page, `class="field ninfer-only"`); n != 5 {
		t.Fatalf("%d ninfer-only fields, want 5", n)
	}
	js := string(e.do(t, "GET", "/app.js", "").body)
	for _, s := range []string{
		"ChatLib.fieldKeys(S.catalog.entries.map((e) => e.key), draftEngine())",
		"ChatLib.serverKeys(draftEngine())", "Any other Basalt option: Custom options.",
		"basaltExe: $(\"s-basalt\").value.trim()", "basaltPython: $(\"s-basalt-python\").value.trim()",
		"engineBadge(eng)", "engineBadge(engineOfItem(m))", "ChatLib.familyLabel(",
		`"Set basalt.exe in Settings"`, "!exeMissing(p)",
		`"Expert cache hit"`, `"RAM warnings"`, "r.lastAcceptPct", "r.lastExpertHitPct", "r.lastWarning",
		`ev.kind === "monitor-warn"`, `$("tuner-body").classList.toggle("hidden", basalt)`, `openTuner(tunable[0])`,
		"ChatLib.newProfileOptions(ChatLib.engineOf(m))",
	} {
		if !strings.Contains(js, s) {
			t.Fatalf("app.js has no %q", s)
		}
	}
	if strings.Contains(js, "FAMILY_LABELS[") {
		t.Fatal("app.js still has its own family labels")
	}
	lib := string(e.do(t, "GET", "/chatlib.js", "").body)
	for _, s := range []string{
		`const BASALT_COMMON = ["max-context"]`,
		`"kv", "max-running", "spec", "drafter", "vision", "reasoning-effort",`,
		`qwen4exp: "Qwen4"`,
	} {
		if !strings.Contains(lib, s) {
			t.Fatalf("chatlib.js has no %q", s)
		}
	}
}

// Stage 21.11: POST /api/settings/check answers the setup of the form's paths without saving;
// app.js checks while typing, shows the running engine's version in the header and the
// per-engine image hint in the Chat tab.
func TestSettingsCheckRouteAndUIFixes(t *testing.T) {
	e := newEnv(t, true)
	var res struct {
		Settings struct {
			ModelsDir string `json:"modelsDir"`
		} `json:"settings"`
		Setup struct {
			Ready     bool `json:"ready"`
			ModelsDir struct {
				OK    bool   `json:"ok"`
				Error string `json:"error"`
			} `json:"modelsDir"`
		} `json:"setup"`
	}
	e.do(t, "POST", "/api/settings/check", `{"modelsDir": "rel"}`).json(t, &res)
	if res.Settings.ModelsDir != "rel" || res.Setup.Ready || res.Setup.ModelsDir.OK || !strings.Contains(res.Setup.ModelsDir.Error, "absolute") {
		t.Fatalf("%+v", res)
	}
	var cur struct {
		Settings struct {
			ModelsDir string `json:"modelsDir"`
		} `json:"settings"`
	}
	e.do(t, "GET", "/api/settings", "").json(t, &cur)
	if cur.Settings.ModelsDir == "rel" {
		t.Fatal("check saved the settings")
	}
	if r := e.do(t, "POST", "/api/settings/check", `{"bogus": 1}`); r.status != 400 {
		t.Fatalf("unknown field: %d", r.status)
	}
	js := string(e.do(t, "GET", "/app.js", "").body)
	for _, s := range []string{
		`api("POST", "/api/settings/check", settingsPaths())`, `$(id).addEventListener("input", checkSettingsSoon)`,
		`$("ninfer-version").textContent = engineVersion(st)`, "ChatLib.engineVersion(st, st.server.run && runEngine(st.server.run))",
		`p.options.vision === "dynamic"`, "set vision to dynamic in the profile's Server options",
		"${bc.version ? ` ${bc.version}` : \"\"}",
	} {
		if !strings.Contains(js, s) {
			t.Fatalf("app.js has no %q", s)
		}
	}
	if strings.Contains(js, "NO_VISION") {
		t.Fatal("app.js still has the ninfer-only image hint")
	}
}
