package config

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func touch(t *testing.T, path string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
}

func launchNames(t *testing.T, s *Store) []string {
	t.Helper()
	es, err := os.ReadDir(s.LaunchDir())
	if err != nil {
		t.Fatal(err)
	}
	var out []string
	for _, e := range es {
		out = append(out, e.Name())
	}
	return out
}

func TestSweepLaunch(t *testing.T) {
	s := newStore(t)
	for _, n := range []string{"a.ini", "a.json", "A-B.json", "a-b.totals.json", "a-b.ini", "a.totals.json",
		"tuner-16384.ini", "tuner-32768.json", "gone.ini", "gone.totals.json", "notes.txt", "l.args", "gone.args"} {
		touch(t, filepath.Join(s.LaunchDir(), n))
	}
	touch(t, filepath.Join(s.LaunchDir(), "sub", "x.ini"))
	// keep: ninfer profile "a" (no totals), Basalt profile "a-b" (case differs on disk)
	removed, failed, err := s.SweepLaunch([]string{"a.ini", "a-b.json", "a-b.totals.json", "l.args"})
	if err != nil || len(failed) != 0 {
		t.Fatalf("err %v failed %v", err, failed)
	}
	if got := launchNames(t, s); !slices.Equal(got, []string{"A-B.json", "a-b.totals.json", "a.ini", "l.args"}) {
		t.Fatalf("kept %v", got)
	}
	slices.Sort(removed)
	want := []string{"a-b.ini", "a.json", "a.totals.json", "gone.args", "gone.ini", "gone.totals.json", "notes.txt", "sub",
		"tuner-16384.ini", "tuner-32768.json"}
	if !slices.Equal(removed, want) {
		t.Fatalf("removed %v, want %v", removed, want)
	}
}

func TestSweepLaunchMissingFolder(t *testing.T) {
	s := newStore(t)
	os.RemoveAll(s.LaunchDir())
	removed, failed, err := s.SweepLaunch(nil)
	if err != nil || removed != nil || failed != nil {
		t.Fatalf("%v %v %v", removed, failed, err)
	}
}

func TestDeleteProfileRemovesLaunchFiles(t *testing.T) {
	s := newStore(t)
	for _, id := range []string{"p1", "p1-x"} {
		if err := s.PutProfile(NewProfile(id, "m.ninfer")); err != nil {
			t.Fatal(err)
		}
		for _, ext := range []string{".ini", ".json", ".args", ".totals.json"} {
			touch(t, s.LaunchPathExt(id, ext))
		}
	}
	if err := s.DeleteProfile("p1"); err != nil {
		t.Fatal(err)
	}
	if got := launchNames(t, s); !slices.Equal(got, []string{"p1-x.args", "p1-x.ini", "p1-x.json", "p1-x.totals.json"}) {
		t.Fatalf("left %v", got)
	}
}

func TestTunerTempBase(t *testing.T) {
	a, _ := Open(filepath.Join(t.TempDir(), "one"))
	b, _ := Open(filepath.Join(t.TempDir(), "two"))
	ta, tb := a.TunerTempBase(), b.TunerTempBase()
	if ta == tb || !strings.HasPrefix(ta, filepath.Join(os.TempDir(), "infer-hub")+string(filepath.Separator)) {
		t.Fatalf("%s %s", ta, tb)
	}
	up, _ := Open(strings.ToUpper(a.Dir))
	if up.TunerTempBase() != ta {
		t.Fatal("not case-insensitive")
	}
}
