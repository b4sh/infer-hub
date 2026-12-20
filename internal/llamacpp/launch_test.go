package llamacpp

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
)

func profile(model string, opts map[string]any) *config.Profile {
	p := config.NewProfile("l", model)
	p.Options = opts
	return &p
}

func problems(t *testing.T, err error) []string {
	t.Helper()
	var le *launch.Error
	if !errors.As(err, &le) {
		t.Fatalf("not a launch.Error: %v", err)
	}
	return le.Problems
}

func TestBuildArgv(t *testing.T) {
	models := `C:\models`
	p := profile(`Muse\m.gguf`, map[string]any{
		"ctx-size": json.Number("32768"), "n-gpu-layers": "auto", "fit": "on", "jinja": true,
		"mmproj-offload": false, "mmproj": `Muse\mmproj-m.gguf`, "model-draft": `D:\other\dflash.gguf`,
		"spec-type": "draft-dflash", "temp": 0.6, "alias": "muse", "no-mmap": true,
	})
	l, err := Build(launch.Input{Profile: p, ModelsDir: models, Port: 8081})
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"-m", `C:\models\Muse\m.gguf`, "--host", "127.0.0.1", "--port", "8081",
		"--ctx-size", "32768", "--n-gpu-layers", "auto", "--fit", "on", "--mmproj", `C:\models\Muse\mmproj-m.gguf`,
		"--no-mmproj-offload", "--model-draft", `D:\other\dflash.gguf`, "--spec-type", "draft-dflash", "--jinja",
		"--temp", "0.6", "--alias", "muse", "--no-mmap"}
	if strings.Join(l.Args, "|") != strings.Join(want, "|") {
		t.Fatalf("args\n%q\nwant\n%q", l.Args, want)
	}
	if l.Ini != strings.Join(want, "\n")+"\n" {
		t.Fatalf("file %q", l.Ini)
	}
	if l.ModelPath != `C:\models\Muse\m.gguf` || l.Options["ctx-size"] != json.Number("32768") {
		t.Fatalf("%+v", l)
	}
	if got := Argv(`C:\llama\llama-server.exe`, l.Args); got[0] != `C:\llama\llama-server.exe` || len(got) != len(want)+1 {
		t.Fatal(got)
	}
	if Dir(`C:\llama\llama-server.exe`) != `C:\llama` {
		t.Fatal("dir")
	}
	// an absolute model path stays; without an alias the file name is the model id
	l, err = Build(launch.Input{Profile: profile(`D:\m.gguf`, nil), ModelsDir: models, Port: 1})
	if err != nil || l.Args[1] != `D:\m.gguf` || len(l.Args) != 8 || l.Args[6] != "--alias" || l.Args[7] != "m" {
		t.Fatal(l, err)
	}
}

func TestDefaultAlias(t *testing.T) {
	for in, want := range map[string]string{
		`C:\models\Qwen\Qwen3-8B-Q4_K_M.gguf`:          "Qwen3-8B-Q4_K_M",
		`C:\models\big\Big-Q8_0-00001-of-00003.GGUF`:   "Big-Q8_0",
		`C:\models\x\model.v2`:                         "model.v2",
		`D:\a\gemma-3-27b-it-q4_0-00002-of-00002.gguf`: "gemma-3-27b-it-q4_0",
	} {
		if got := DefaultAlias(in); got != want {
			t.Errorf("%s: %q, want %q", in, got, want)
		}
	}
}

func TestBuildNamesAndOverrides(t *testing.T) {
	p := profile("m.gguf", map[string]any{"--CTX_SIZE": 4096, " Flash_Attn ": "on"})
	l, err := Build(launch.Input{Profile: p, ModelsDir: `C:\m`, Port: 9, Overrides: map[string]any{"ctx-size": 2048, "flash-attn": nil}})
	if err != nil {
		t.Fatal(err)
	}
	if got := strings.Join(l.Args[6:], " "); got != "--alias m --ctx-size 2048" {
		t.Fatalf("%q", got)
	}
}

func TestBuildErrors(t *testing.T) {
	for _, c := range []struct {
		opts map[string]any
		want string
	}{
		{map[string]any{"model": "x"}, `option "model" comes from`},
		{map[string]any{"--Host": "0.0.0.0"}, `option "host" is set by the launcher`},
		{map[string]any{"PORT": 1}, `option "port"`},
		{map[string]any{"config": "x"}, `option "config"`},
		{map[string]any{"hf-repo": "a/b"}, `option "hf-repo" downloads`},
		{map[string]any{"hf_token": "x"}, `option "hf-token" downloads`},
		{map[string]any{"models-preset": "x"}, `"models-preset" is router mode`},
		{map[string]any{"models-dir": "x"}, `"models-dir" is router mode`},
		{map[string]any{"": 1}, "invalid option name"},
		{map[string]any{"a b": 1}, "invalid option name"},
		{map[string]any{"-x": 1}, "invalid option name"},
		{map[string]any{"alias": ""}, "alias must not be empty"},
		{map[string]any{"alias": "a\nb"}, "alias must be a single line"},
		{map[string]any{"temp": math.Inf(1)}, "temp must be a finite number"},
		{map[string]any{"temp": json.Number("NaN")}, "temp must be a finite number"},
		{map[string]any{"lora": []any{"a"}}, "lora must be a string, number or boolean"},
		{map[string]any{"ctx-size": 1, "CTX_SIZE": 2}, "are the same option"},
	} {
		_, err := Build(launch.Input{Profile: profile("m.gguf", c.opts), ModelsDir: `C:\m`, Port: 8081})
		if err == nil {
			t.Errorf("%v: no error", c.opts)
			continue
		}
		if ps := problems(t, err); !strings.Contains(strings.Join(ps, "; "), c.want) {
			t.Errorf("%v: %v, want %q", c.opts, ps, c.want)
		}
		if err := Validate(profile("m.gguf", c.opts), `C:\m`); err == nil {
			t.Errorf("%v: Validate passed", c.opts)
		}
	}
	// not errors: unknown options, values outside the catalog (warnings, 36.5)
	ok := map[string]any{"bogus-flag": 3, "cache-type-k": "q3", "n-gpu-layers": -5, "no-thing": false}
	if err := Validate(profile("m.gguf", ok), `C:\m`); err != nil {
		t.Fatal(err)
	}
	if _, err := Build(launch.Input{Profile: profile("m.gguf", nil), Port: 8081}); err == nil {
		t.Error("relative model without models dir: no error")
	}
	if _, err := Build(launch.Input{Profile: profile("m.gguf", nil), ModelsDir: `C:\m`, Port: 0}); err == nil {
		t.Error("port 0: no error")
	}
}

func TestWrite(t *testing.T) {
	path := filepath.Join(t.TempDir(), "launch", "l.args")
	os.MkdirAll(filepath.Dir(path), 0o755)
	l, err := Write(launch.Input{Profile: profile("m.gguf", map[string]any{"jinja": false}), ModelsDir: `C:\m`, Port: 8081}, path)
	if err != nil {
		t.Fatal(err)
	}
	b, _ := os.ReadFile(path)
	if string(b) != l.Ini || !strings.HasSuffix(string(b), "--no-jinja\n") {
		t.Fatalf("%q", b)
	}
	if _, err := Write(launch.Input{Profile: profile("m.gguf", map[string]any{"port": 1}), ModelsDir: `C:\m`, Port: 8081}, path); err == nil {
		t.Fatal("reserved written")
	}
	if b2, _ := os.ReadFile(path); string(b2) != string(b) {
		t.Fatal("file changed on error")
	}
}

// Review of Stage 36: names normalized for the rest of the runner; malformed names and two
// spellings of one option stay as typed (the launch reports them).
func TestNormalizeKeys(t *testing.T) {
	got := NormalizeKeys(map[string]any{"--ctx-size": 1, "MMPROJ": "a", "Flash_Attn": "on", "bad name": 2, "TEMP": 0.5, "temp": 0.7})
	want := map[string]any{"ctx-size": 1, "mmproj": "a", "flash-attn": "on", "bad name": 2, "TEMP": 0.5, "temp": 0.7}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("%v", got)
	}
	if NormalizeKeys(nil) != nil {
		t.Fatal("nil")
	}
}

func TestUnsetContext(t *testing.T) {
	dir := t.TempDir()
	m := filepath.Join(dir, "m.gguf")
	if err := NewGGUF().Str("general.architecture", "muse-glimmer").U32("muse-glimmer.context_length", 1048576).Write(m); err != nil {
		t.Fatal(err)
	}
	none := filepath.Join(dir, "n.gguf")
	if err := WriteTestGGUF(none, "llama", ""); err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		opts  map[string]any
		model string
		want  int
	}{
		{map[string]any{"fit": "off"}, m, 1048576},
		{map[string]any{"--FIT": "off"}, m, 1048576},
		{map[string]any{}, m, 0},                // fit on: from the log
		{map[string]any{"fit": "on"}, m, 0},     // the same
		{map[string]any{"fit": "off"}, none, 0}, // no context_length
		{map[string]any{"fit": "off"}, filepath.Join(dir, "missing.gguf"), 0},
	} {
		if got := UnsetContext(c.opts, c.model); got != c.want {
			t.Errorf("%v %s: %d, want %d", c.opts, filepath.Base(c.model), got, c.want)
		}
	}
}
