package memopts

import (
	"encoding/binary"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"infer-hub/internal/memopts/memtest"
)

func ninferFile(manifest string, pad int) []byte { return memtest.File(manifest, pad) }

func manifestJSON(textType string) string {
	return `{"components":{"text":{"config":{"architectures":["X"],"model_type":"` + textType +
		`"}},"vision":{"config":{"model_type":"` + textType + `_vision"},"target":"text"}},"objects":[]}`
}

func writeFile(t *testing.T, dir, name string, b []byte) string {
	t.Helper()
	p := filepath.Join(dir, name)
	if err := os.WriteFile(p, b, 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestReadManifest(t *testing.T) {
	dir := t.TempDir()
	p := writeFile(t, dir, "a.ninfer", ninferFile(manifestJSON("inkling2"), 100))
	m, err := ReadManifest(p)
	if err != nil {
		t.Fatal(err)
	}
	if m.Version != 3 || m.TextModelType() != "inkling2" || m.Components["vision"].ModelType != "inkling2_vision" ||
		len(m.Components["text"].Architectures) != 1 {
		t.Fatalf("%+v", m)
	}
}

func TestReadManifestFamily(t *testing.T) {
	dir := t.TempDir()
	cases := []struct {
		name string
		data []byte
		want string
		ok   bool
	}{
		{"ink.ninfer", ninferFile(manifestJSON("inkling2"), 10), FamilyInkling2, true},
		{"qw.ninfer", ninferFile(manifestJSON("qwen3_5_text"), 0), FamilyQwen35Core, true},
		{"gemma.ninfer", ninferFile(manifestJSON("gemma4"), 10), FamilyNone, false},
		{"magic.ninfer", append([]byte("GGUF\x00\x00\x00\x03"), ninferFile(manifestJSON("inkling2"), 0)[8:]...), FamilyNone, false},
		{"short.ninfer", []byte("NINFER\x00\x03"), FamilyNone, false},
		{"trunc.ninfer", ninferFile(manifestJSON("inkling2"), 0)[:60], FamilyNone, false},
		{"badjson.ninfer", ninferFile(`{"components":`, 10), FamilyNone, false},
	}
	for _, c := range cases {
		p := writeFile(t, dir, c.name, c.data)
		fam, err := ReadManifestFamily(p)
		if fam != c.want || (err == nil) != c.ok {
			t.Errorf("%s: %q, %v; want %q ok=%v", c.name, fam, err, c.want, c.ok)
		}
	}
	// a length past the limit is refused before reading
	big := ninferFile(manifestJSON("inkling2"), 0)
	binary.LittleEndian.PutUint64(big[8:16], maxManifestSize+1)
	if _, err := ReadManifestFamily(writeFile(t, dir, "big.ninfer", big)); err == nil || !strings.Contains(err.Error(), "out of range") {
		t.Fatalf("oversized: %v", err)
	}
	if _, err := ReadManifestFamily(filepath.Join(dir, "missing.ninfer")); err == nil {
		t.Fatal("missing file read")
	}
}

func TestFamilyManifestFirst(t *testing.T) {
	dir := t.TempDir()
	// renamed models: the manifest wins over the name
	cav := writeFile(t, dir, "Caveling-2-Mini-GSQ-RCO-IQ3_S-ninfer-v3.ninfer", ninferFile(manifestJSON("inkling2"), 10))
	bonsai := writeFile(t, dir, "Ternary-Bonsai-2.5-27B-PQ2_0-ninfer-v3.ninfer", ninferFile(manifestJSON("qwen3_5_text"), 10))
	misnamed := writeFile(t, dir, "Qwen3.8-actually-inkling.ninfer", ninferFile(manifestJSON("inkling2"), 10))
	// no manifest family: the name decides
	unknown := writeFile(t, dir, "Inkling-2-unknown-type.ninfer", ninferFile(manifestJSON("future_arch"), 10))
	fake := writeFile(t, dir, "Qwen3.8-fake.ninfer", []byte("not a model"))
	cases := map[string]string{
		cav:      FamilyInkling2,
		bonsai:   FamilyQwen35Core,
		misnamed: FamilyInkling2,
		unknown:  FamilyInkling2,
		fake:     FamilyQwen35Core,
		filepath.Join(dir, "Inkling-2-missing.ninfer"): FamilyInkling2,
		filepath.Join(dir, "missing.ninfer"):           FamilyNone,
		dir:                                            FamilyNone,
	}
	for p, want := range cases {
		if got := Family(p); got != want {
			t.Errorf("Family(%s) = %q, want %q", filepath.Base(p), got, want)
		}
	}
}

func TestFamilyCacheFollowsFileChanges(t *testing.T) {
	dir := t.TempDir()
	p := writeFile(t, dir, "model.ninfer", ninferFile(manifestJSON("inkling2"), 10))
	if got := Family(p); got != FamilyInkling2 {
		t.Fatalf("first: %q", got)
	}
	if got := Family(p); got != FamilyInkling2 { // cached
		t.Fatalf("cached: %q", got)
	}
	// replaced by another model: new size and mtime invalidate the entry
	writeFile(t, dir, "model.ninfer", ninferFile(manifestJSON("qwen3_5_text"), 50))
	later := time.Now().Add(time.Minute)
	if err := os.Chtimes(p, later, later); err != nil {
		t.Fatal(err)
	}
	if got := Family(p); got != FamilyQwen35Core {
		t.Fatalf("after replace: %q", got)
	}
}

var qwen4Model, ngramTable = memtest.Qwen4Model, memtest.NgramTable

func TestNgramTables(t *testing.T) {
	dir := t.TempDir()
	read := func(name, manifest string) *Manifest {
		t.Helper()
		m, err := ReadManifest(writeFile(t, dir, name, ninferFile(manifest, 50)))
		if err != nil {
			t.Fatal(err)
		}
		return m
	}
	model := read("Qwen4.ninfer", qwen4Model(248320, 3, 8, false))
	bound := read("Qwen4-self.ninfer", qwen4Model(248320, 3, 8, true))
	table := read("table.ninfer", ngramTable(248320, 3, 8))
	other := read("table2.ninfer", ngramTable(248320, 2, 8))
	plain := read("ink.ninfer", manifestJSON("inkling2"))
	noText := read("x.ninfer", `{"components":{"vision":{"config":{"model_type":"v"}}}}`)

	for _, c := range []struct {
		name                    string
		m                       *Manifest
		model, table, needTable bool
	}{
		{"qwen4", model, true, false, true},
		{"qwen4 with its table", bound, true, false, false},
		{"table", table, false, true, false},
		{"inkling", plain, true, false, false},
		{"no text, no ngram", noText, false, false, false},
	} {
		if c.m.IsModel() != c.model || c.m.IsNgramTable() != c.table || c.m.NeedsTable() != c.needTable {
			t.Errorf("%s: IsModel %v IsNgramTable %v NeedsTable %v", c.name, c.m.IsModel(), c.m.IsNgramTable(), c.m.NeedsTable())
		}
	}
	if !model.TableMatches(table) || !bound.TableMatches(table) {
		t.Error("the table does not match its model")
	}
	if model.TableMatches(other) || model.TableMatches(model) || model.TableMatches(nil) || plain.TableMatches(table) {
		t.Error("TableMatches accepts a non-matching file")
	}
	if c := table.Components["ngram"]; c.VocabSize != 248320 || c.NgramSize != 3 || c.HeadsPerNgram != 8 {
		t.Errorf("ngram shape %+v", c)
	}
	if fam, err := ReadManifestFamily(filepath.Join(dir, "Qwen4.ninfer")); fam != FamilyFlashNext || err != nil {
		t.Errorf("family %q %v", fam, err)
	}
	// renamed file: the manifest decides
	p := writeFile(t, dir, "renamed-35b.ninfer", ninferFile(qwen4Model(1, 3, 8, false), 0))
	if Family(p) != FamilyFlashNext {
		t.Error("renamed Qwen4 not detected from the manifest")
	}
	if _, err := ReadManifestFamily(filepath.Join(dir, "table.ninfer")); err == nil {
		t.Error("a table has no family")
	}
}

func TestCachedManifest(t *testing.T) {
	dir := t.TempDir()
	p := writeFile(t, dir, "q.ninfer", ninferFile(qwen4Model(10, 3, 8, false), 0))
	a, err := CachedManifest(p)
	if err != nil || !a.NeedsTable() {
		t.Fatal(a, err)
	}
	if b, _ := CachedManifest(p); b != a {
		t.Error("not cached")
	}
	writeFile(t, dir, "q.ninfer", ninferFile(ngramTable(10, 3, 8), 100))
	os.Chtimes(p, time.Now().Add(time.Hour), time.Now().Add(time.Hour))
	if c, err := CachedManifest(p); err != nil || !c.IsNgramTable() {
		t.Error("cache does not follow the file", c, err)
	}
	if _, err := CachedManifest(filepath.Join(dir, "missing.ninfer")); err == nil {
		t.Error("missing file")
	}
}
