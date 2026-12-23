package app

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"infer-hub/internal/basalt"
	"infer-hub/internal/config"
	"infer-hub/internal/llamacpp"
	"infer-hub/internal/memopts/memtest"
	"infer-hub/internal/supervisor"
)

func moeStr(b *bool) string {
	if b == nil {
		return "unknown"
	}
	if *b {
		return "moe"
	}
	return "dense"
}

// moeJSON is the "moe" field of v as JSON: "true", "false" or "" when absent.
func moeJSON(t *testing.T, v any) string {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	var m map[string]json.RawMessage
	json.Unmarshal(b, &m)
	return string(m["moe"])
}

// Stage 39.2: moe (true / false / absent) on the models of GET /api/models and on the run in
// /api/status, for every engine, from the file that is started; a later edit of the profile's
// model does not change the run's value, and an unreadable header does not block a start.
func TestMoEModelsAndRun(t *testing.T) {
	e := basaltEnv(t)
	ctx := context.Background()
	patch, _ := json.Marshal(map[string]any{"llamaServerExe": copyAs(t, "llama-server.exe")})
	if _, err := e.app.UpdateSettings(ctx, patch); err != nil {
		t.Fatal(err)
	}
	m := e.models
	write := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	// basalt
	write(basalt.WriteTestPackKV(filepath.Join(m, "bm.basalt"), "BM", map[string]any{"general.architecture": "qwen4exp", "qwen4exp.expert_count": 256}))
	write(basalt.WriteTestPackKV(filepath.Join(m, "bd.basalt"), "BD", map[string]any{"general.architecture": "muse"}))
	os.WriteFile(filepath.Join(m, "bu.basalt"), []byte("junk"), 0o644)
	// llama.cpp
	write(llamacpp.NewGGUF().Str("general.architecture", "qwen3moe").U32("qwen3moe.expert_count", 128).Write(filepath.Join(m, "lm.gguf")))
	write(llamacpp.WriteTestGGUF(filepath.Join(m, "ld.gguf"), "llama", "LD"))
	write(llamacpp.WriteTestGGUF(filepath.Join(m, "lu.gguf"), "", "LU"))
	// ninfer
	memtest.Write(t, m, "nm.ninfer", `{"components":{"text":{"config":{"model_type":"qwen3_5_moe_text","num_experts":256}}}}`)
	memtest.Write(t, m, "nd.ninfer", `{"components":{"text":{"config":{"model_type":"qwen3_5_text","intermediate_size":17408}}}}`)
	os.WriteFile(filepath.Join(m, "nu.ninfer"), []byte("junk"), 0o644)

	want := map[string]string{"bm.basalt": "true", "bd.basalt": "false", "bu.basalt": "",
		"lm.gguf": "true", "ld.gguf": "false", "lu.gguf": "",
		"nm.ninfer": "true", "nd.ninfer": "false", "nu.ninfer": ""}
	ms, err := e.app.Models()
	if err != nil {
		t.Fatal(err)
	}
	seen := 0
	for _, mv := range ms.Models {
		w, ok := want[mv.File]
		if !ok {
			continue
		}
		seen++
		if got := moeJSON(t, mv); got != w {
			t.Errorf("models %s: moe %q, want %q", mv.File, got, w)
		}
	}
	if seen != len(want) {
		t.Fatalf("models %+v", ms.Models)
	}

	for file, w := range want {
		id := "p-" + strings.ReplaceAll(file, ".", "-")
		p := config.DefaultProfile(id, file)
		engineKindFor(file).ApplyDefaults(&p, m, nil)
		if _, err := e.app.CreateProfile(p); err != nil {
			t.Fatalf("%s: %v", file, err)
		}
		if err := e.app.StartServer(id); err != nil {
			t.Fatalf("%s: %v", file, err)
		}
		if st := waitStart(t, e); st != supervisor.Ready {
			t.Fatalf("%s: %s %+v", file, st, lastError(e))
		}
		run := e.app.Status(ctx, false).Server.Run
		if got := moeJSON(t, run); got != w {
			t.Errorf("run %s: moe %q, want %q", file, got, w)
		}
		// the run keeps the started file's value when the profile now names another model
		other := map[bool]string{true: "bd.basalt", false: "bm.basalt"}[w == "true"]
		if strings.HasSuffix(file, ".gguf") {
			other = map[bool]string{true: "ld.gguf", false: "lm.gguf"}[w == "true"]
		} else if strings.HasSuffix(file, ".ninfer") {
			other = map[bool]string{true: "nd.ninfer", false: "nm.ninfer"}[w == "true"]
		}
		pv, perr := e.app.Profile(id)
		if perr != nil {
			t.Fatal(perr)
		}
		pv.Profile.Model = other
		if _, err := e.app.PutProfile(id, pv.Profile); err != nil {
			t.Fatalf("%s: edit: %v", file, err)
		}
		run = e.app.Status(ctx, false).Server.Run
		if got := moeJSON(t, run); got != w {
			t.Errorf("run %s after edit: moe %q, want %q", file, got, w)
		}
		if run.Model != file { // the head names the file that runs, not the edited one
			t.Errorf("run %s after edit: model %q", file, run.Model)
		}
		e.app.StopServer()
	}
}

func engineKindFor(file string) config.ModelKind {
	switch filepath.Ext(file) {
	case ".basalt":
		return basalt.Models{}
	case ".gguf":
		return llamacpp.Models{}
	}
	return config.NinferModels{}
}

// Stage 39.6: moe on the profile views (list and one profile) from the profile's current model
// file, for every engine; follows a saved model change; absent for a missing file.
func TestMoEProfileViews(t *testing.T) {
	e := newEnv(t, true)
	m := e.models
	write := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	write(basalt.WriteTestPackKV(filepath.Join(m, "bm.basalt"), "BM", map[string]any{"general.architecture": "qwen4exp", "qwen4exp.expert_count": 256}))
	write(basalt.WriteTestPackKV(filepath.Join(m, "bd.basalt"), "BD", map[string]any{"general.architecture": "muse"}))
	os.WriteFile(filepath.Join(m, "bu.basalt"), []byte("junk"), 0o644)
	write(llamacpp.NewGGUF().Str("general.architecture", "qwen3moe").U32("qwen3moe.expert_count", 128).Write(filepath.Join(m, "lm.gguf")))
	write(llamacpp.WriteTestGGUF(filepath.Join(m, "ld.gguf"), "llama", "LD"))
	write(llamacpp.WriteTestGGUF(filepath.Join(m, "lu.gguf"), "", "LU"))
	memtest.Write(t, m, "nm.ninfer", `{"components":{"text":{"config":{"model_type":"qwen3_5_moe_text","num_experts":256}}}}`)
	memtest.Write(t, m, "nd.ninfer", `{"components":{"text":{"config":{"model_type":"qwen3_5_text","intermediate_size":17408}}}}`)
	os.WriteFile(filepath.Join(m, "nu.ninfer"), []byte("junk"), 0o644)
	want := map[string]string{"bm.basalt": "true", "bd.basalt": "false", "bu.basalt": "",
		"lm.gguf": "true", "ld.gguf": "false", "lu.gguf": "",
		"nm.ninfer": "true", "nd.ninfer": "false", "nu.ninfer": ""}
	id := func(file string) string { return "p-" + strings.ReplaceAll(file, ".", "-") }
	for file := range want {
		p := config.DefaultProfile(id(file), file)
		engineKindFor(file).ApplyDefaults(&p, m, nil)
		if _, err := e.app.CreateProfile(p); err != nil {
			t.Fatalf("%s: %v", file, err)
		}
	}
	list, err := e.app.Profiles()
	if err != nil {
		t.Fatal(err)
	}
	seen := 0
	for _, v := range list {
		if w, ok := want[v.Model]; ok {
			seen++
			if got := moeJSON(t, v); got != w {
				t.Errorf("list %s: moe %q, want %q", v.Model, got, w)
			}
		}
	}
	if seen != len(want) {
		t.Fatalf("list %+v", list)
	}
	for file, w := range want {
		v, err := e.app.Profile(id(file))
		if err != nil {
			t.Fatal(err)
		}
		if got := moeJSON(t, v); got != w {
			t.Errorf("profile %s: moe %q, want %q", file, got, w)
		}
	}
	// a saved model change: dense -> MoE
	v, _ := e.app.Profile(id("nd.ninfer"))
	v.Profile.Model = "nm.ninfer"
	saved, perr := e.app.PutProfile(v.ID, v.Profile)
	if perr != nil {
		t.Fatal(perr)
	}
	if got := moeJSON(t, saved); got != "true" {
		t.Errorf("after the model change: moe %q", got)
	}
	// a missing file: no moe
	os.Remove(filepath.Join(m, "bd.basalt"))
	if v, _ := e.app.Profile(id("bd.basalt")); v.ModelExists || moeJSON(t, v) != "" {
		t.Errorf("missing file: %+v moe %q", v.ModelExists, moeJSON(t, v))
	}
}

// Stage 39.7: the run keeps the options it started with (normalized); a later edit of the
// profile's spec does not change them.
func TestRunOptionsKeptAfterEdit(t *testing.T) {
	e := newEnv(t, true)
	ctx := context.Background()
	p := config.DefaultProfile("n", "m.ninfer")
	p.Options["spec"] = "dspark"
	if _, err := e.app.CreateProfile(p); err != nil {
		t.Fatal(err)
	}
	if err := e.app.StartServer("n"); err != nil {
		t.Fatal(err)
	}
	if st := waitStart(t, e); st != supervisor.Ready {
		t.Fatalf("%s %+v", st, lastError(e))
	}
	defer e.app.StopServer()
	run := e.app.Status(ctx, false).Server.Run
	if run.Options["spec"] != "dspark" || run.Options["max-context"] == nil {
		t.Fatalf("run options %v", run.Options)
	}
	pv, perr := e.app.Profile("n")
	if perr != nil {
		t.Fatal(perr)
	}
	pv.Profile.Options["spec"] = "none"
	if _, err := e.app.PutProfile("n", pv.Profile); err != nil {
		t.Fatal(err)
	}
	if got := e.app.Status(ctx, false).Server.Run.Options["spec"]; got != "dspark" {
		t.Fatalf("run spec after the edit: %v", got)
	}
	b, _ := json.Marshal(e.app.Status(ctx, false).Server.Run)
	if !strings.Contains(string(b), `"options":{`) || !strings.Contains(string(b), `"spec":"dspark"`) {
		t.Fatalf("status JSON %s", b)
	}
}

// Stage 39.7 review: a run started with no options has "options": {} in the status (not absent,
// which would make the Monitor take the edited profile's options), on every engine.
func TestRunOptionsEmpty(t *testing.T) {
	e := basaltEnv(t)
	ctx := context.Background()
	patch, _ := json.Marshal(map[string]any{"llamaServerExe": copyAs(t, "llama-server.exe")})
	if _, err := e.app.UpdateSettings(ctx, patch); err != nil {
		t.Fatal(err)
	}
	if err := llamacpp.WriteTestGGUF(filepath.Join(e.models, "l.gguf"), "llama", "L"); err != nil {
		t.Fatal(err)
	}
	for _, file := range []string{"m.ninfer", "b.basalt", "l.gguf"} {
		id := "e-" + strings.ReplaceAll(file, ".", "-")
		p := config.NewProfile(id, file)
		p.Options = map[string]any{}
		if _, err := e.app.CreateProfile(p); err != nil {
			t.Fatalf("%s: %v", file, err)
		}
		if err := e.app.StartServer(id); err != nil {
			t.Fatalf("%s: %v", file, err)
		}
		if st := waitStart(t, e); st != supervisor.Ready {
			t.Fatalf("%s: %s %+v", file, st, lastError(e))
		}
		b, _ := json.Marshal(e.app.Status(ctx, false).Server.Run)
		if !strings.Contains(string(b), `"options":{}`) {
			t.Errorf("%s: status run %s", file, b)
		}
		e.app.StopServer()
	}
}
