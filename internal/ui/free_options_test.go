package ui

import (
	"encoding/json"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"infer-hub/internal/app"
	"infer-hub/internal/basalt"
)

// Stage 33.3: unknown options and values outside the catalog save with 200 + warnings and come
// back unchanged; a reserved name gives 400 however it is written.
func TestFreeOptionsAPI(t *testing.T) {
	e := newEnv(t, true)
	if err := basalt.WriteTestPack(filepath.Join(e.app.Settings().ModelsDir, "Q.basalt"), "Q", "qwen4exp"); err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		name, model string
		options     string
		warnings    []string
		preview     string
	}{
		{"basalt", "Q.basalt", `{"engine.x-y":1,"kv":"fp99","ple-inflight":64,"vision":true}`,
			[]string{`"x-y"`, "kv must be one of", `"ple-inflight"`, "vision must be one of"}, `"ple-inflight": 64`},
		{"ninfer", "m.ninfer", `{"kv-dtype":"fp4","my-flag":"x","structured-output":false}`,
			[]string{"kv-dtype must be one of", "structured-output false"}, "my-flag = x\n"},
	} {
		t.Run(c.name, func(t *testing.T) {
			body := `{"id":"` + c.name + `","model":"` + c.model + `","options":` + c.options + `}`
			r := e.do(t, "PUT", "/api/profiles/"+c.name, body)
			want(t, r, 200)
			var saved struct{ Warnings []string }
			json.Unmarshal(r.body, &saved)
			var pv app.Preview
			e.do(t, "POST", "/api/preview", body).json(t, &pv)
			if !pv.OK || len(pv.Errors) != 0 || !strings.Contains(pv.Ini, c.preview) || !reflect.DeepEqual(pv.Warnings, saved.Warnings) {
				t.Fatalf("preview %+v, saved %q", pv, saved.Warnings)
			}
			if len(saved.Warnings) != len(c.warnings) {
				t.Fatalf("warnings %q", saved.Warnings)
			}
			for _, w := range c.warnings {
				if !strings.Contains(strings.Join(saved.Warnings, "\n"), w) {
					t.Fatalf("no %q in %q", w, saved.Warnings)
				}
			}
			var got struct{ Options json.RawMessage }
			var a, b any
			json.Unmarshal(e.do(t, "GET", "/api/profiles/"+c.name, "").body, &got)
			json.Unmarshal(got.Options, &a)
			json.Unmarshal([]byte(c.options), &b)
			if !reflect.DeepEqual(a, b) {
				t.Fatalf("came back as %s", got.Options)
			}
		})
	}
	for _, o := range []string{`{"port":1}`, `{"--Host":"x"}`, `{"server.port":1}`, `{"entry.model":"x"}`} {
		r := e.do(t, "PUT", "/api/profiles/r", `{"id":"r","model":"Q.basalt","options":`+o+`}`)
		want(t, r, 400)
		if !strings.Contains(string(r.body), "problems") {
			t.Fatalf("%s: %s", o, r.body)
		}
	}
}

// The page explains Basalt's prefixes, no longer says other flags are refused, and has a place
// for warnings apart from errors in the basic view.
func TestFreeOptionsPage(t *testing.T) {
	e := newEnv(t, false)
	page := string(e.do(t, "GET", "/", "").body)
	for _, s := range []string{`id="free-hint-basalt"`, "<code>engine.name</code>", `id="basic-errors"`, `id="basic-warnings"`} {
		if !strings.Contains(page, s) {
			t.Fatalf("index.html has no %q", s)
		}
	}
	if i := strings.Index(page, `id="basic-warnings"`); i < strings.Index(page, `id="btn-start"`) {
		t.Fatal("warnings must be on the Save / Start row")
	}
	js := string(e.do(t, "GET", "/app.js", "").body)
	if strings.Contains(js, "flags are refused") || !strings.Contains(js, "(not in the list)") {
		t.Fatal("app.js: old hint, or no mark for a value outside the list")
	}
}
