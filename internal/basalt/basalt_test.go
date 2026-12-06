package basalt

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"infer-hub/internal/config"
)

// writePack writes a synthetic .basalt (WriteTestPack).
func writePack(t *testing.T, path, name, arch string) {
	t.Helper()
	if err := WriteTestPack(path, name, arch); err != nil {
		t.Fatal(err)
	}
}

func TestReadHeader(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "q.basalt")
	writePack(t, p, "Qwen4-35B-A3B", "qwen4exp")
	h, err := ReadHeader(p)
	if err != nil {
		t.Fatal(err)
	}
	if h.Version != 2 || h.Name != "Qwen4-35B-A3B" || h.Arch != "qwen4exp" || len(h.Sections) != 2 || h.Sections[1].Name != "meta" {
		t.Fatalf("%+v", h)
	}
	if Family(p) != "qwen4exp" {
		t.Fatal("family")
	}

	bad := filepath.Join(dir, "bad.basalt")
	os.WriteFile(bad, append([]byte("NOTBASLT"), make([]byte, HeaderBytes)...), 0o644)
	if _, err := ReadHeader(bad); !errors.Is(err, ErrNotBasalt) {
		t.Fatalf("bad magic: %v", err)
	}
	short := filepath.Join(dir, "short.basalt")
	os.WriteFile(short, []byte("BASALTMF"), 0o644)
	if _, err := ReadHeader(short); err == nil {
		t.Fatal("short file accepted")
	}
	v1 := filepath.Join(dir, "v1.basalt")
	b, _ := os.ReadFile(p)
	binary.LittleEndian.PutUint32(b[8:], 1)
	os.WriteFile(v1, b, 0o644)
	if _, err := ReadHeader(v1); err == nil || !strings.Contains(err.Error(), "version 1") {
		t.Fatalf("version: %v", err)
	}
	nometa := filepath.Join(dir, "nometa.basalt")
	b, _ = os.ReadFile(p)
	binary.LittleEndian.PutUint32(b[12:], 1) // only the tokenizer section
	os.WriteFile(nometa, b, 0o644)
	if _, err := ReadHeader(nometa); err == nil || !strings.Contains(err.Error(), "no meta") {
		t.Fatalf("no meta: %v", err)
	}
	for _, f := range []string{bad, short, v1, nometa, filepath.Join(dir, "missing.basalt")} {
		if Family(f) != "" {
			t.Errorf("%s: family %q", f, Family(f))
		}
	}
}

func TestCachedHeader(t *testing.T) {
	p := filepath.Join(t.TempDir(), "g.basalt")
	writePack(t, p, "Gemma", "gemma4")
	a, _ := CachedHeader(p)
	b, _ := CachedHeader(p)
	if a == nil || a != b {
		t.Fatal("not cached")
	}
	if _, err := CachedHeader(filepath.Dir(p)); err == nil {
		t.Fatal("directory accepted")
	}
}

func TestScan(t *testing.T) {
	dir := t.TempDir()
	writePack(t, filepath.Join(dir, "top.basalt"), "Top", "inkling2")
	writePack(t, filepath.Join(dir, "Qwen4-Pack", "Qwen4-NVFP4.basalt"), "Qwen4-35B-A3B", "qwen4exp")
	writePack(t, filepath.Join(dir, "a", "b", "deep.basalt"), "Deep", "qwen4exp") // two levels: not scanned
	os.WriteFile(filepath.Join(dir, "broken.BASALT"), []byte("x"), 0o644)         // unreadable: still a model
	os.WriteFile(filepath.Join(dir, "m.ninfer"), []byte("x"), 0o644)
	os.MkdirAll(filepath.Join(dir, "dir.basalt"), 0o755) // a folder named *.basalt is not a model
	ms, ts, err := Models{}.ScanDir(dir)
	if err != nil || len(ts) != 0 {
		t.Fatal(err, ts)
	}
	var files []string
	for _, m := range ms {
		files = append(files, m.File)
	}
	got := strings.Join(files, "|")
	for _, w := range []string{"top.basalt", filepath.Join("Qwen4-Pack", "Qwen4-NVFP4.basalt"), "broken.BASALT"} {
		if !strings.Contains(got, w) {
			t.Errorf("missing %s in %s", w, got)
		}
	}
	if len(ms) != 3 {
		t.Fatalf("%s", got)
	}
	if Family(filepath.Join(dir, "Qwen4-Pack", "Qwen4-NVFP4.basalt")) != "qwen4exp" || Family(filepath.Join(dir, "broken.BASALT")) != "" {
		t.Fatal("family")
	}
}

func TestDefaultProfilesAndRescan(t *testing.T) {
	dir := t.TempDir()
	writePack(t, filepath.Join(dir, "Qwen4-Pack", "Qwen4-35B-A3B-NVFP4.basalt"), "Qwen4-35B-A3B", "qwen4exp")
	writePack(t, filepath.Join(dir, "gemma.basalt"), "Gemma", "gemma4")
	os.WriteFile(filepath.Join(dir, "unknown.basalt"), []byte("x"), 0o644)
	os.WriteFile(filepath.Join(dir, "m.ninfer"), []byte("x"), 0o644)
	s, err := config.Open(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	s.SetModelKinds([]config.ModelKind{config.NinferModels{}, Models{}})
	models, created, err := s.EnsureDefaultProfiles(dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(models) != 4 || len(created) != 4 {
		t.Fatalf("models %v created %v", models, created)
	}
	q, err := s.Profile("qwen4-35b-a3b-nvfp4-default")
	if err != nil {
		t.Fatal(err, created)
	}
	if q.Model != filepath.Join("Qwen4-Pack", "Qwen4-35B-A3B-NVFP4.basalt") || q.Name != "Qwen4-35B-A3B-NVFP4" {
		t.Fatalf("%+v", q)
	}
	want := map[string]string{"max-context": "32768", "kv": "int8", "max-running": "1", "ram-reserve-mib": "3072", "checkpoint-pool-mib": "1024"}
	if len(q.Options) != len(want) {
		t.Fatalf("options %v", q.Options)
	}
	for k, v := range want {
		if got := q.Options[k]; got == nil || toString(got) != v {
			t.Errorf("%s = %v, want %s", k, got, v)
		}
	}
	if q.ContextStepDown.Enabled || !q.StrictTools.Enabled || q.Source != config.SourceDefault {
		t.Fatalf("%+v", q)
	}
	if !q.ModelExists(dir) || q.ModelPath(dir) != filepath.Join(dir, "Qwen4-Pack", "Qwen4-35B-A3B-NVFP4.basalt") {
		t.Fatal("model path")
	}
	// gemma4 and an unreadable pack: no kv (the engine's own default)
	for _, id := range []string{"gemma-default", "unknown-default"} {
		p, err := s.Profile(id)
		if err != nil {
			t.Fatal(err)
		}
		if _, ok := p.Options["kv"]; ok || p.Options["max-context"] == nil {
			t.Fatalf("%s: %v", id, p.Options)
		}
	}
	// the ninfer model keeps ninfer's default profile
	n, _ := s.Profile("m-default")
	if n.Options["spec"] != "none" || !n.ContextStepDown.Enabled {
		t.Fatalf("%+v", n)
	}
	// rescan: nothing new
	_, again, err := s.EnsureDefaultProfiles(dir)
	if err != nil || len(again) != 0 {
		t.Fatalf("rescan created %v %v", again, err)
	}
	ps, _ := s.Profiles()
	if len(ps) != 4 {
		t.Fatalf("%d profiles", len(ps))
	}
}

func toString(v any) string {
	switch x := v.(type) {
	case json.Number:
		return x.String()
	case string:
		return x
	}
	b, _ := json.Marshal(v)
	return string(b)
}

// The reference pack, when present (env BASALT_MODEL): only the header is read.
func TestRealPackHeader(t *testing.T) {
	p := os.Getenv("BASALT_MODEL")
	if p == "" {
		t.Skip("set BASALT_MODEL")
	}
	h, err := ReadHeader(p)
	if err != nil {
		t.Fatal(err)
	}
	if h.Arch == "" || h.Name == "" || len(h.Sections) < 2 {
		t.Fatalf("%+v", h)
	}
	t.Logf("%s: arch %s, name %s, %d sections", filepath.Base(p), h.Arch, h.Name, len(h.Sections))
}
