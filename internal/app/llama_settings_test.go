package app

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"infer-hub/internal/config"
	"infer-hub/internal/llamacpp"
	"infer-hub/internal/supervisor"
	"infer-hub/internal/testsrv"
)

// copyAs copies the test binary to <tmp>\name (a fake engine exe).
func copyAs(t *testing.T, name string) string {
	exe := filepath.Join(t.TempDir(), name)
	b, err := os.ReadFile(testsrv.Exe())
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(exe, b, 0o755); err != nil {
		t.Fatal(err)
	}
	return exe
}

// Stage 36.3: llamaServerExe in UpdateSettings, CheckSettings and Setup.
func TestLlamaSettings(t *testing.T) {
	e := newEnv(t, true)
	ctx := context.Background()
	put := func(v any) (*SettingsResult, *Error) {
		b, _ := json.Marshal(v)
		return e.app.UpdateSettings(ctx, b)
	}
	st := e.app.Status(ctx, false)
	if !st.Setup.Ready || st.Setup.Llama.OK || st.Setup.Llama.Error != "not set" {
		t.Fatalf("%+v", st.Setup)
	}
	junk := filepath.Join(t.TempDir(), "llama-server.exe")
	os.WriteFile(junk, []byte("x"), 0o644)
	for _, c := range []struct {
		patch map[string]any
		msg   string
	}{
		{map[string]any{"llamaServerExe": `relative\llama-server.exe`}, "absolute"},
		{map[string]any{"llamaServerExe": filepath.Join(filepath.Dir(junk), "llama-cli.exe")}, "must name llama-server.exe"},
		{map[string]any{"llamaServerExe": filepath.Join(t.TempDir(), "llama-server.exe")}, "not found"},
	} {
		_, err := put(c.patch)
		kindOf(t, err, 400, KindInvalid)
		if !strings.Contains(err.Message, c.msg) {
			t.Errorf("%v: %q, want %q", c.patch, err.Message, c.msg)
		}
	}
	// a folder is completed with llama-server.exe; not a program: OK without a version
	res, err := put(map[string]any{"llamaServerExe": `"` + filepath.Dir(junk) + `"`})
	if err != nil || res.Settings.LlamaServerExe != junk || !res.Setup.Llama.OK || res.Setup.Llama.Version != "" || !res.Setup.Ready {
		t.Fatalf("%+v %v", res, err)
	}
	// the fake: version from the `version:` line on stderr
	exe := copyAs(t, "llama-server.exe")
	chk, _ := json.Marshal(map[string]any{"llamaServerExe": exe})
	cres, cerr := e.app.CheckSettings(ctx, chk)
	if cerr != nil || cres.Setup.Llama.Version != testsrv.FakeLlamaVersion {
		t.Fatalf("check %+v %v", cres, cerr)
	}
	if saved, _ := e.store.Settings(); saved.LlamaServerExe != junk {
		t.Fatal("CheckSettings saved")
	}
	if res, err = put(map[string]any{"llamaServerExe": exe}); err != nil || res.Setup.Llama.Version != testsrv.FakeLlamaVersion {
		t.Fatalf("%+v %v", res, err)
	}
	if saved, _ := e.store.Settings(); saved.LlamaServerExe != exe {
		t.Fatalf("saved %+v", saved)
	}
	if res, err = put(map[string]any{"llamaServerExe": ""}); err != nil || res.Setup.Llama.OK {
		t.Fatalf("%+v %v", res, err)
	}
}

func TestLlamaSettingsBusy(t *testing.T) {
	e := newEnv(t, true)
	exe := copyAs(t, "llama-server.exe")
	if err := e.app.StartServer("m-default"); err != nil {
		t.Fatal(err)
	}
	e.waitState(t, supervisor.Ready)
	b, _ := json.Marshal(map[string]any{"llamaServerExe": exe})
	_, err := e.app.UpdateSettings(context.Background(), b)
	kindOf(t, err, 409, KindConflict)
	if !strings.Contains(err.Message, "llamaServerExe") {
		t.Error(err.Message)
	}
	e.app.StopServer()
}

// Stage 36.3: the models list has the GGUF model (engine, family), not its sidecars; a rescan
// makes one default profile with the sidecars.
func TestLlamaModelsAndDefaultProfile(t *testing.T) {
	e := newEnv(t, true)
	for rel, arch := range map[string]string{`Muse\Muse-IQ3_XXS.gguf`: "muse-glimmer", `Muse\mmproj-Muse.gguf`: "clip",
		`Muse\dflash-Muse.gguf`: "dflash"} {
		if err := llamacpp.WriteTestGGUF(filepath.Join(e.models, rel), arch, "Muse"); err != nil {
			t.Fatal(err)
		}
	}
	r, err := e.app.Rescan()
	if err != nil {
		t.Fatal(err)
	}
	var found *ModelView
	for i, m := range r.Models {
		if strings.Contains(strings.ToLower(m.File), "mmproj") || strings.Contains(m.File, "dflash") {
			t.Errorf("sidecar listed: %s", m.File)
		}
		if m.File == `Muse\Muse-IQ3_XXS.gguf` {
			found = &r.Models[i]
		}
	}
	if found == nil || found.Engine != "llamacpp" || found.Family != "muse-glimmer" {
		t.Fatalf("%+v", r.Models)
	}
	if len(r.Created) != 1 || r.Created[0] != "muse-iq3_xxs-default" {
		t.Fatalf("created %v", r.Created)
	}
	p, perr := e.app.Profile("muse-iq3_xxs-default")
	if perr != nil || p.Options["mmproj"] != `Muse\mmproj-Muse.gguf` || p.Options["spec-type"] != "draft-dflash" || p.Options["mmproj-offload"] != false {
		t.Fatalf("%+v %v", p, perr)
	}
	if r, _ = e.app.Rescan(); len(r.Created) != 0 {
		t.Fatalf("rescan created %v", r.Created)
	}
}

// Stage 36.4: a llama.cpp profile previews as the .args text and `llama-server.exe <args>`.
func TestLlamaPreview(t *testing.T) {
	e := newEnv(t, true)
	if err := llamacpp.WriteTestGGUF(filepath.Join(e.models, `M\m.gguf`), "llama", "M"); err != nil {
		t.Fatal(err)
	}
	p := config.NewProfile("l", `M\m.gguf`)
	llamacpp.Models{}.ApplyDefaults(&p, e.models, nil)
	pv := e.app.Preview(p)
	if !pv.OK || pv.Argv[0] != "llama-server.exe" || !strings.HasSuffix(pv.IniPath, "l.args") ||
		pv.Ini != strings.Join(pv.Argv[1:], "\n")+"\n" || !strings.Contains(pv.CommandLine, "--ctx-size 32768") {
		t.Fatalf("%+v", pv)
	}
	if len(pv.Warnings) != 0 {
		t.Fatalf("default profile warnings %v", pv.Warnings)
	}
	p.Options["cache-type-k"] = "q3"
	if pv = e.app.Preview(p); !pv.OK || len(pv.Warnings) != 1 || !strings.Contains(pv.Warnings[0], "cache-type-k") {
		t.Fatalf("warnings %+v", pv)
	}
	p.Options["port"] = 1
	if pv = e.app.Preview(p); pv.OK || len(pv.Errors) == 0 {
		t.Fatalf("%+v", pv)
	}
}
