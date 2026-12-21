package usage

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"infer-hub/internal/config"
)

var t0 = time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)

func open(t *testing.T, interval time.Duration) (*Store, string) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "usage.json")
	s, err := Open(path, interval)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { s.Close() })
	return s, path
}

func (s *Store) writeCount() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.writes
}

func TestAddSums(t *testing.T) {
	s, _ := open(t, time.Hour)
	if _, ok := s.Get("a"); ok {
		t.Fatal("empty store has counters")
	}
	s.Add("a", 204, 0, 200, t0)
	s.Add("a", 204, 203, 150, t0.Add(time.Minute))
	s.Add("b", 10, 50, 5, t0.Add(2*time.Minute)) // cached > prompt is capped
	s.Add("b", -1, -1, -1, t0.Add(3*time.Minute))
	s.Add("", 1, 1, 1, t0) // no profile: ignored
	a, _ := s.Get("a")
	want := Counters{Requests: 2, PromptTokens: 408, CachedTokens: 203, OutputTokens: 350, Since: t0, LastAt: t0.Add(time.Minute)}
	if a != want {
		t.Fatalf("a = %+v, want %+v", a, want)
	}
	b, _ := s.Get("b")
	if b.Requests != 2 || b.PromptTokens != 10 || b.CachedTokens != 10 || b.OutputTokens != 5 || !b.Since.Equal(t0.Add(2*time.Minute)) {
		t.Fatalf("b = %+v", b)
	}
	if all := s.All(); len(all) != 2 {
		t.Fatalf("all %v", all)
	}
	all := s.All()
	delete(all, "a")
	if _, ok := s.Get("a"); !ok {
		t.Fatal("All must return a copy")
	}
}

func TestResetAndDelete(t *testing.T) {
	s, path := open(t, time.Hour)
	s.Add("a", 100, 0, 10, t0)
	s.Add("b", 100, 0, 10, t0)
	if err := s.Reset("a"); err != nil {
		t.Fatal(err)
	}
	if _, ok := s.Get("a"); ok {
		t.Fatal("reset kept counters")
	}
	// reset writes at once (the interval is an hour)
	if s2, err := Open(path, 0); err != nil || len(s2.All()) != 1 {
		t.Fatalf("after reset on disk: %v %v", s2.All(), err)
	}
	// a new since starts with the next request
	s.Add("a", 1, 0, 1, t0.Add(time.Hour))
	if a, _ := s.Get("a"); a.Requests != 1 || !a.Since.Equal(t0.Add(time.Hour)) {
		t.Fatalf("after reset: %+v", a)
	}
	if err := s.Delete("b"); err != nil {
		t.Fatal(err)
	}
	if s2, _ := Open(path, 0); len(s2.All()) != 1 {
		t.Fatalf("after delete on disk: %v", s2.All())
	}
	n := s.writeCount()
	if err := s.Reset("missing"); err != nil || s.writeCount() != n {
		t.Fatalf("reset of an unknown id wrote the file: %v", err)
	}
}

func TestDebounce(t *testing.T) {
	s, path := open(t, 150*time.Millisecond)
	for i := 0; i < 20; i++ {
		s.Add("a", 10, 0, 1, t0)
	}
	if _, err := os.Stat(path); err == nil {
		t.Fatal("written before the interval")
	}
	deadline := time.Now().Add(3 * time.Second)
	for s.writeCount() == 0 && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	if n := s.writeCount(); n != 1 {
		t.Fatalf("writes %d after one interval, want 1", n)
	}
	time.Sleep(300 * time.Millisecond)
	if n := s.writeCount(); n != 1 {
		t.Fatalf("idle store wrote again: %d", n)
	}
	s2, err := Open(path, 0)
	if c, _ := s2.Get("a"); err != nil || c.Requests != 20 || c.PromptTokens != 200 {
		t.Fatalf("on disk: %+v %v", c, err)
	}
}

func TestFlushAndClose(t *testing.T) {
	s, path := open(t, time.Hour)
	if err := s.Flush(); err != nil || s.writeCount() != 0 {
		t.Fatalf("flush of a clean store wrote: %v", err)
	}
	s.Add("a", 5, 0, 5, t0)
	if err := s.Flush(); err != nil || s.writeCount() != 1 {
		t.Fatalf("flush: %v writes %d", err, s.writeCount())
	}
	s.Add("a", 5, 0, 5, t0)
	if err := s.Close(); err != nil {
		t.Fatal(err)
	}
	s.Add("a", 5, 0, 5, t0) // ignored after Close
	s2, _ := Open(path, 0)
	if c, _ := s2.Get("a"); c.Requests != 2 {
		t.Fatalf("after close: %+v", c)
	}
	b, _ := os.ReadFile(path)
	var f struct {
		Schema   int                        `json:"schema"`
		Profiles map[string]json.RawMessage `json:"profiles"`
	}
	if err := json.Unmarshal(b, &f); err != nil || f.Schema != 2 || !strings.Contains(string(f.Profiles["a"]), `"since": "2026-12-03T10:00:00Z"`) {
		t.Fatalf("file: %s %v", b, err)
	}
	if m, _ := filepath.Glob(filepath.Join(filepath.Dir(path), "*.tmp")); len(m) != 0 {
		t.Fatalf("temp files left: %v", m)
	}
}

func TestOpenBadFiles(t *testing.T) {
	dir := t.TempDir()
	for name, body := range map[string]string{
		"broken": "{not json",
		"newer":  `{"schema":3,"profiles":{"a":{"requests":1}}}`,
	} {
		path := filepath.Join(dir, name+".json")
		if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
		s, err := Open(path, 0)
		if err == nil || s == nil || len(s.All()) != 0 {
			t.Fatalf("%s: store %v err %v", name, s, err)
		}
		s.Add("x", 1, 0, 1, t0) // still usable
		if _, ok := s.Get("x"); !ok {
			t.Fatalf("%s: store not usable", name)
		}
		if err := s.Close(); err != nil {
			t.Fatalf("%s: close: %v", name, err)
		}
		got, _ := os.ReadFile(path)
		switch name {
		case "broken": // moved aside, then a fresh file
			if bad, _ := os.ReadFile(path + BadSuffix); string(bad) != body {
				t.Fatalf("broken: %s holds %q", BadSuffix, bad)
			}
			if !strings.Contains(string(got), `"x"`) || !strings.Contains(err.Error(), "moved to") {
				t.Fatalf("broken: file %s, err %v", got, err)
			}
		case "newer": // never overwritten
			if string(got) != body || !strings.Contains(err.Error(), "memory only") {
				t.Fatalf("newer: file %s, err %v", got, err)
			}
			if _, serr := os.Stat(path + BadSuffix); serr == nil {
				t.Fatal("newer: moved aside")
			}
		}
	}
	// a file that cannot be read (here a directory) is kept and nothing is written
	path := filepath.Join(dir, "dir.json")
	os.Mkdir(path, 0o755)
	s, err := Open(path, 0)
	if err == nil || !strings.Contains(err.Error(), "memory only") {
		t.Fatalf("dir: %v", err)
	}
	s.Add("x", 1, 0, 1, t0)
	if err := s.Close(); err != nil {
		t.Fatalf("dir: close: %v", err)
	}
	if st, err := os.Stat(path); err != nil || !st.IsDir() {
		t.Fatalf("dir: replaced: %v", err)
	}
	// a BOM and an older file without schema load
	path = filepath.Join(dir, "bom.json")
	os.WriteFile(path, []byte("\xef\xbb\xbf"+`{"profiles":{"a":{"requests":3,"promptTokens":9}}}`), 0o644)
	s, err = Open(path, 0)
	if c, _ := s.Get("a"); err != nil || c.Requests != 3 || c.PromptTokens != 9 {
		t.Fatalf("bom: %+v %v", c, err)
	}
}

func TestBackgroundWriteError(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "usage.json")
	s, _ := Open(path, 20*time.Millisecond)
	if err := os.Mkdir(path, 0o755); err != nil { // a directory where the file should be
		t.Fatal(err)
	}
	errs := make(chan error, 1)
	s.OnError = func(err error) { errs <- err }
	s.Add("a", 1, 0, 1, t0)
	select {
	case err := <-errs:
		if !strings.Contains(err.Error(), "usage") {
			t.Fatal(err)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("no error reported")
	}
	if _, ok := s.Get("a"); !ok {
		t.Fatal("counters lost after a failed write")
	}
}

func TestCost(t *testing.T) {
	c := Counters{PromptTokens: 2_000_000, CachedTokens: 1_500_000, OutputTokens: 400_000}
	if _, ok := Cost(c, nil); ok {
		t.Fatal("cost without pricing")
	}
	near := func(got, want float64) bool { return math.Abs(got-want) < 1e-9 }
	// no cached price: all prompt tokens at the input price
	if got, ok := Cost(c, &config.Pricing{InPerMTok: 0.25, OutPerMTok: 2}); !ok || !near(got, 2*0.25+0.4*2) {
		t.Fatalf("without cached price: %v", got)
	}
	cached := 0.025
	want := 0.5*0.25 + 1.5*0.025 + 0.4*2
	if got, ok := Cost(c, &config.Pricing{InPerMTok: 0.25, CachedInPerMTok: &cached, OutPerMTok: 2}); !ok || !near(got, want) {
		t.Fatalf("with cached price: %v, want %v", got, want)
	}
	zero := 0.0
	if got, _ := Cost(c, &config.Pricing{InPerMTok: 1, CachedInPerMTok: &zero, OutPerMTok: 0}); !near(got, 0.5) {
		t.Fatalf("free cache: %v", got)
	}
	if got, ok := Cost(Counters{}, &config.Pricing{InPerMTok: 3, OutPerMTok: 15}); !ok || got != 0 {
		t.Fatalf("empty: %v %v", got, ok)
	}
}

// Stage 38.4: energy counters are absent until energy is added, sum up, survive a reload, are
// cleared by Reset; a schema 1 file loads without them.
func TestEnergy(t *testing.T) {
	s, path := open(t, time.Hour)
	s.Add("a", 10, 0, 10, t0)
	if c, _ := s.Get("a"); c.EnergyWh != nil || c.RequestEnergyWh != nil {
		t.Fatalf("energy without AddEnergy: %+v", c)
	}
	s.Flush()
	if b, _ := os.ReadFile(path); strings.Contains(string(b), "nergy") {
		t.Fatalf("energy in file: %s", b)
	}
	s.AddEnergy("a", 1.5, 0.5, t0.Add(time.Minute))
	s.AddEnergy("a", 2, 0, t0.Add(2*time.Minute))
	s.AddEnergy("a", -1, -1, t0) // negative counts as 0
	s.AddEnergy("", 1, 1, t0)    // no profile: ignored
	c, _ := s.Get("a")
	if *c.EnergyWh != 3.5 || *c.RequestEnergyWh != 0.5 || !c.Since.Equal(t0) || c.Requests != 1 {
		t.Fatalf("%+v", c)
	}
	// energy before any request sets since; a later request keeps it
	s.AddEnergy("b", 1, 0, t0)
	s.Add("b", 1, 0, 1, t0.Add(time.Hour))
	if c, _ := s.Get("b"); !c.Since.Equal(t0) || c.Requests != 1 || *c.EnergyWh != 1 {
		t.Fatalf("b: %+v", c)
	}
	if err := s.Close(); err != nil {
		t.Fatal(err)
	}
	b, _ := os.ReadFile(path)
	if !strings.Contains(string(b), `"energyWh": 3.5,`) || !strings.Contains(string(b), `"requestEnergyWh": 0.5,`) {
		t.Fatalf("file: %s", b)
	}
	s2, err := Open(path, time.Hour)
	if err != nil {
		t.Fatal(err)
	}
	defer s2.Close()
	if c, _ := s2.Get("a"); c.EnergyWh == nil || *c.EnergyWh != 3.5 {
		t.Fatalf("reloaded: %+v", c)
	}
	s2.Reset("a")
	s2.Add("a", 1, 0, 1, t0)
	if c, _ := s2.Get("a"); c.EnergyWh != nil {
		t.Fatalf("after reset: %+v", c)
	}

	old := filepath.Join(t.TempDir(), "usage.json")
	os.WriteFile(old, []byte(`{"schema":1,"profiles":{"a":{"requests":3,"since":"2026-12-03T10:00:00Z"}}}`), 0o644)
	s3, err := Open(old, time.Hour)
	if c, _ := s3.Get("a"); err != nil || c.Requests != 3 || c.EnergyWh != nil {
		t.Fatalf("schema 1: %+v %v", c, err)
	}
	s3.Close()
}
