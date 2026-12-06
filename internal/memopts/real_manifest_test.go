//go:build e2e

package memopts

// Stage 19.1: read the header of every .ninfer file in NINFER_MODELS and print what it holds.
//
//	go test -tags e2e -run TestRealManifests -v ./internal/memopts/

import (
	"encoding/binary"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"
)

func TestRealManifests(t *testing.T) {
	dir := os.Getenv("NINFER_MODELS")
	if dir == "" {
		t.Skip("NINFER_MODELS not set")
	}
	files, err := filepath.Glob(filepath.Join(dir, "*.ninfer"))
	if err != nil || len(files) == 0 {
		t.Fatalf("no .ninfer files in %s (%v)", dir, err)
	}
	for _, p := range files {
		f, err := os.Open(p)
		if err != nil {
			t.Fatal(err)
		}
		var h [headerSize]byte
		_, err = io.ReadFull(f, h[:])
		f.Close()
		if err != nil {
			t.Fatalf("%s: %v", p, err)
		}
		m, err := ReadManifest(p)
		if err != nil {
			t.Errorf("%s: %v", filepath.Base(p), err)
			continue
		}
		var comps []string
		for k, c := range m.Components {
			comps = append(comps, k+"="+c.ModelType)
		}
		sort.Strings(comps)
		fam, ferr := ReadManifestFamily(p)
		t.Logf("%s: version %d, manifest area %d B, family %q (name rule %q), %s",
			filepath.Base(p), h[7], binary.LittleEndian.Uint64(h[8:16]), fam, familyFromName(p), strings.Join(comps, ", "))
		if m.IsNgramTable() {
			t.Logf("%s: n-gram table, shape %+v", filepath.Base(p), m.Components["ngram"])
			continue
		}
		if m.NeedsTable() {
			t.Logf("%s: needs a separate n-gram table, shape %+v", filepath.Base(p), m.Components["ngram"])
		}
		if ferr != nil {
			t.Errorf("%s: no family from the manifest: %v", filepath.Base(p), ferr)
		}
		if Family(p) != fam {
			t.Errorf("%s: Family does not use the manifest", filepath.Base(p))
		}
	}
}
