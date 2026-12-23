package ui

import (
	"path/filepath"
	"strings"
	"testing"

	"infer-hub/internal/app"
	"infer-hub/internal/llamacpp"
)

// Stage 36.7: the API fields the page needs for llama.cpp: engine and family (architecture) on
// models, profiles and the catalog; the model folder's sidecars for the mmproj / model-draft
// pickers; a .gguf profile without llamaServerExe cannot start; the tuner refuses it.
func TestLlamaUIAPI(t *testing.T) {
	e := newEnv(t, true)
	models := e.app.Settings().ModelsDir
	rel := filepath.Join("M", "Muse-30B-IQ3.gguf")
	for _, f := range []struct{ name, arch string }{
		{"Muse-30B-IQ3.gguf", "muse-glimmer"},
		{"mmproj-Muse-Q4_K_M.gguf", "clip"},
		{"dflash-Muse-Q4_K_M.gguf", "dflash"},
	} {
		if err := llamacpp.WriteTestGGUF(filepath.Join(models, "M", f.name), f.arch, "Muse"); err != nil {
			t.Fatal(err)
		}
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
	if got[rel] != [2]string{"llamacpp", "muse-glimmer"} || len(got) != 2 {
		t.Fatalf("models %v (sidecars must not be listed)", got)
	}

	var pv map[string]any
	e.do(t, "GET", "/api/profiles/"+id, "").json(t, &pv)
	opts, _ := pv["options"].(map[string]any)
	if pv["engine"] != "llamacpp" || opts["ctx-size"] != float64(32768) || opts["mmproj"] == nil || opts["model-draft"] == nil {
		t.Fatalf("%+v", pv)
	}

	var c app.OptionsCatalog
	e.do(t, "GET", "/api/options/catalog?model="+strings.ReplaceAll(rel, `\`, "%5C"), "").json(t, &c)
	keys := map[string]string{}
	for _, x := range c.Entries {
		keys[x.Key] = x.Type
	}
	if c.Engine != "llamacpp" || c.Family != "muse-glimmer" || keys["ctx-size"] == "" || keys["mmproj"] != "path" || keys["model-draft"] != "path" {
		t.Fatalf("%+v", c)
	}
	if c.Sidecars == nil || len(c.Sidecars.Vision) != 1 || len(c.Sidecars.Drafters) != 1 ||
		!strings.HasSuffix(c.Sidecars.Vision[0], "mmproj-Muse-Q4_K_M.gguf") || !strings.HasSuffix(c.Sidecars.Drafters[0], "dflash-Muse-Q4_K_M.gguf") {
		t.Fatalf("sidecars %+v", c.Sidecars)
	}
	var nc app.OptionsCatalog // a fresh value: decoding into c would keep its Sidecars
	e.do(t, "GET", "/api/options/catalog?model=m.ninfer", "").json(t, &nc)
	if nc.Engine != "ninfer" || nc.Sidecars != nil {
		t.Fatalf("%+v", nc)
	}

	r := e.do(t, "POST", "/api/server/start", `{"profileId":"`+id+`"}`)
	want(t, r, 409)
	if !strings.Contains(string(r.body), "set llama-server.exe in Settings") {
		t.Fatal(string(r.body))
	}
	r = e.do(t, "POST", "/api/tuner/start", `{"profileId":"`+id+`"}`)
	want(t, r, 400)
	if !strings.Contains(string(r.body), "ninfer profiles only") || !strings.Contains(string(r.body), "fit") {
		t.Fatal(string(r.body))
	}

	// the folder picker knows llama-server.exe (the dialog itself is not shown here)
	r = e.do(t, "POST", "/api/pick", `{"kind":"bogus"}`)
	if r.status != 400 {
		t.Fatalf("bogus kind: %d", r.status)
	}
}

// Stage 36.7: the page has the llama.cpp Settings field, the per-engine editor parts, the
// sidecar pickers, the preview warnings, the tuner note and the Chat image hint.
func TestLlamaUIPage(t *testing.T) {
	e := newEnv(t, false)
	page := string(e.do(t, "GET", "/", "").body)
	for _, s := range []string{
		`id="s-llama"`, `data-pick="llama"`, `id="s-llama-check"`, "llama-server.exe, for *.gguf models",
		`id="tuner-llama"`, `id="preview-warnings"`, `id="preview-ini-label"`, `id="sd-hint"`,
		`<div class="field stepdown">`,
	} {
		if !strings.Contains(page, s) {
			t.Fatalf("index.html has no %q", s)
		}
	}
	js := string(e.do(t, "GET", "/app.js", "").body)
	for _, s := range []string{
		`llamaServerExe: $("s-llama").value.trim()`, `$("s-llama").value = s.llamaServerExe || ""`,
		`"Set llama-server.exe in Settings"`, "Not set: *.gguf models are listed but cannot start",
		"ChatLib.sidecarChoices(S.catalog.sidecars, e.key, cur)", "ChatLib.drafterSpecType(field.value, S.catalog.sidecars)",
		"sidecars: c.sidecars || null", "ChatLib.contextKey(draftEngine())",
		`(r.warnings || []).map((w) => el("li", { textContent: w }))`,
		`$("tuner-llama").classList.toggle("hidden", eng !== "llamacpp")`,
		"return !!p.options.mmproj", "choose an mmproj file in the profile's Server options",
		`llamacpp: "Runs on llama.cpp (llama-server.exe)"`,
	} {
		if !strings.Contains(js, s) {
			t.Fatalf("app.js has no %q", s)
		}
	}
	lib := string(e.do(t, "GET", "/chatlib.js", "").body)
	for _, s := range []string{`engine === "llamacpp" ? ["ctx-size"]`, `"muse-glimmer": "Muse Glimmer"`, `if (/\.gguf$/i.test(m)) return "llamacpp"`} {
		if !strings.Contains(lib, s) {
			t.Fatalf("chatlib.js has no %q", s)
		}
	}
}
