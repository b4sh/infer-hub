package engine

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"infer-hub/internal/config"
	"infer-hub/internal/launch"
	"infer-hub/internal/logparse"
	"infer-hub/internal/memopts"
)

func TestEngines(t *testing.T) {
	es := All()
	if len(es) != 3 || es[0].Name() != "ninfer" || es[1].Name() != "basalt" || es[2].Name() != "llamacpp" {
		t.Fatalf("engines: %v", es)
	}
	if len(ModelKinds()) != len(es) {
		t.Fatal("ModelKinds does not match All")
	}
	if ByName("ninfer") != Ninfer || ByName("basalt") != Basalt || ByName("llamacpp") != Llama || ByName("x") != nil {
		t.Fatal("ByName")
	}
}

func TestExtensionMapping(t *testing.T) {
	for _, c := range []struct {
		ext  string
		want Engine
	}{{".ninfer", Ninfer}, {".NINFER", Ninfer}, {".basalt", Basalt}, {".Basalt", Basalt}, {".gguf", Llama}, {".GGUF", Llama}, {".bin", nil}, {"", nil}} {
		if got := ByExt(c.ext); got != c.want {
			t.Errorf("ByExt(%q) = %v, want %v", c.ext, got, c.want)
		}
	}
	for _, m := range []string{"a.ninfer", `C:\m\B.Ninfer`, "noext", "x.bin"} {
		if ForModel(m) != Ninfer {
			t.Errorf("ForModel(%q) is not ninfer", m)
		}
	}
	if ForModel(`pack\x.basalt`) != Basalt || ForProfile(&config.Profile{Model: "m.basalt"}) != Basalt {
		t.Error("basalt by extension")
	}
	if ForModel(`C:\m\sub\x.gguf`) != Llama || ByLaunchExt(".args") != Llama {
		t.Error("llama.cpp by extension")
	}
	if ForProfile(&config.Profile{Model: "m.ninfer"}) != Ninfer {
		t.Error("ForProfile")
	}
}

// The ninfer engine is the existing ninfer code: same outputs as the packages it wraps.
func TestNinferDelegates(t *testing.T) {
	e := Ninfer
	if e.ModelExt() != config.ModelExt || e.ExeName() != "ninfer-serve.exe" || e.LaunchExt() != ".ini" {
		t.Fatal("names")
	}
	if e.ToolMarker("") != "<|content_invoke_tool_json|>" {
		t.Fatal("marker")
	}
	if e.Family("Qwen4-35B-A3B.ninfer") != memopts.FamilyFlashNext || len(e.Catalog(memopts.FamilyFlashNext)) != len(memopts.For(memopts.FamilyFlashNext)) {
		t.Fatal("family / catalog")
	}
	argv := e.Argv(Cmd{Exe: "s.exe", LaunchPath: "p.ini", Port: 8081, Python: "ignored.exe"})
	want := launch.Argv("s.exe", "p.ini", 8081)
	if len(argv) != len(want) || argv[len(argv)-1] != "8081" {
		t.Fatalf("argv %v", argv)
	}
	if e.Dir(`C:\n\s.exe`) != `C:\n` || e.Command(config.Settings{NinferServe: "x.exe", BasaltExe: "b.exe"}).Exe != "x.exe" {
		t.Fatal("dir / command")
	}
	if e.Env(nil) != nil || len(e.Env([]string{"A=1"})) != 1 {
		t.Fatal("env")
	}
	line := "12:00:00.000 INFO  listening on http://127.0.0.1:8081"
	got, ref := e.Parse(line), logparse.Parse(line)
	if (got == nil) != (ref == nil) || (got != nil && got.Kind != ref.Kind) {
		t.Fatalf("parse %+v vs %+v", got, ref)
	}

	dir := t.TempDir()
	p := config.DefaultProfile("m-default", "m.ninfer")
	if err := e.Validate(&p); err != nil {
		t.Fatal(err)
	}
	ini := filepath.Join(dir, "m.ini")
	l, err := e.Write(launch.Input{Profile: &p, ModelsDir: dir}, ini)
	if err != nil {
		t.Fatal(err)
	}
	b, _ := os.ReadFile(ini)
	if string(b) != l.Ini {
		t.Fatal("written file differs from Build")
	}
	bad := p
	bad.Options = map[string]any{"port": 1}
	if err := e.Validate(&bad); err == nil {
		t.Fatal("bad option accepted")
	}
}

func TestNinferModels(t *testing.T) {
	dir := t.TempDir()
	for _, f := range []string{"b.ninfer", "A.ninfer", "x.bin"} {
		os.WriteFile(filepath.Join(dir, f), []byte("x"), 0o644)
	}
	ms, _, err := config.ScanKinds(dir, ModelKinds())
	if err != nil || len(ms) != 2 || ms[0].File != "A.ninfer" {
		t.Fatalf("scan %v %v", ms, err)
	}
	p := config.DefaultProfile("b-default", "b.ninfer")
	Ninfer.ApplyDefaults(&p, dir, nil)
	if o := p.Options; o["spec"] != "none" || o["max-context"] == nil || !p.ContextStepDown.Enabled {
		t.Fatalf("default profile %+v", p)
	}
}

// The Basalt engine delegates to internal/basalt (launch JSON, argv, cwd at the top directory).
func TestBasaltDelegates(t *testing.T) {
	dir := t.TempDir()
	p := config.DefaultProfile("m-default", "m.basalt")
	Basalt.ApplyDefaults(&p, dir, nil)
	if err := Basalt.Validate(&p); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "m.json")
	l, err := Basalt.Write(launch.Input{Profile: &p, ModelsDir: dir, Port: 8090}, path)
	if err != nil {
		t.Fatal(err)
	}
	if b, _ := os.ReadFile(path); string(b) != l.Ini {
		t.Fatal("written file differs from Build")
	}
	st := config.Settings{NinferServe: "n.exe", BasaltExe: `C:\b\bin\basalt.exe`, BasaltPython: `C:\py\python.exe`}
	c := Basalt.Command(st)
	if c.Exe != st.BasaltExe || c.Python != st.BasaltPython {
		t.Fatalf("command %+v", c)
	}
	c.LaunchPath, c.Port = path, 8090
	argv := Basalt.Argv(c)
	want := []string{st.BasaltExe, "serve", "--config", path, "--python", st.BasaltPython}
	if strings.Join(argv, "|") != strings.Join(want, "|") {
		t.Fatalf("argv %v", argv)
	}
	if Basalt.Dir(st.BasaltExe) != `C:\b` {
		t.Fatal("dir")
	}
	env := []string{`PATH=C:\x`, "A=1"}
	if got := Basalt.Env(env); strings.Join(got, "|") != strings.Join(env, "|") {
		t.Fatalf("env %v", got)
	}
	if Basalt.ExeName() != "basalt.exe" || Basalt.LaunchExt() != ".json" || Basalt.ToolMarker("") != "<tool_call>" ||
		len(Basalt.Catalog("qwen4exp")) == 0 || Basalt.Parse("[server] ready") != nil {
		t.Fatal("basalt engine fields")
	}
}

func TestLaunchFiles(t *testing.T) {
	ps := []config.Profile{config.NewProfile("n", "m.ninfer"), config.NewProfile("b", `sub\m.basalt`),
		config.NewProfile("legacy", "m.bin"), config.NewProfile("l", `sub\m.gguf`)}
	got := strings.Join(KeepLaunchFiles(ps), " ")
	if got != "n.ini b.json b.totals.json legacy.ini l.args" {
		t.Fatalf("keep %q", got)
	}
}

// The llama.cpp engine delegates to internal/llamacpp: .args file, argv = exe + its lines, cwd
// = the exe's folder.
func TestLlamaDelegates(t *testing.T) {
	dir := t.TempDir()
	p := config.DefaultProfile("m-default", "m.gguf")
	Llama.ApplyDefaults(&p, dir, nil)
	if err := Llama.Validate(&p); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "m.args")
	l, err := Llama.Write(launch.Input{Profile: &p, ModelsDir: dir, Port: 8090}, path)
	if err != nil {
		t.Fatal(err)
	}
	if b, _ := os.ReadFile(path); string(b) != l.Ini {
		t.Fatal("written file differs from Build")
	}
	st := config.Settings{LlamaServerExe: `C:\l\llama-server.exe`}
	c := Llama.Command(st)
	if c.Exe != st.LlamaServerExe {
		t.Fatalf("command %+v", c)
	}
	c.LaunchPath, c.Port, c.Args = path, 8090, l.Args
	argv := Llama.Argv(c)
	if argv[0] != st.LlamaServerExe || strings.Join(argv[1:], "\n")+"\n" != l.Ini || !strings.Contains(l.Ini, "--port\n8090\n") {
		t.Fatalf("argv %v", argv)
	}
	if Llama.Dir(st.LlamaServerExe) != `C:\l` || Llama.ExeName() != "llama-server.exe" || Llama.LaunchExt() != ".args" ||
		Llama.HealthPath() != "/health" || len(Llama.Catalog("")) == 0 {
		t.Fatal("llama engine fields")
	}
	bad := p
	bad.Options = map[string]any{"host": "0.0.0.0"}
	if err := Llama.Validate(&bad); err == nil {
		t.Fatal("reserved option accepted")
	}
}

// §3.6: a max-context that a prefix moves to the model entry is still the run's context.
func TestBasaltPrefixedContext(t *testing.T) {
	for _, c := range []struct {
		opts map[string]any
		n    int
		own  bool
	}{
		{map[string]any{"entry.max-context": 4096}, 4096, true},
		{map[string]any{"entry.max-context": "big"}, 0, true},
		{map[string]any{"kv": "int8"}, 0, false},
	} {
		if n, own := Basalt.UnsetContext(&config.Profile{Options: c.opts}, ""); n != c.n || own != c.own {
			t.Errorf("%v: %d %v", c.opts, n, own)
		}
	}
	if o := Basalt.NormalizeOptions(map[string]any{"engine.max-context": 1}); o["max-context"] != 1 {
		t.Error(o)
	}
}
