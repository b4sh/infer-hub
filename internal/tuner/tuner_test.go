package tuner

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"infer-hub/internal/config"
	"infer-hub/internal/gpu"
	"infer-hub/internal/memopts/memtest"
	"infer-hub/internal/testsrv"
)

func TestMain(m *testing.M) {
	testsrv.MaybeRun()
	os.Exit(m.Run())
}

type launchRec struct {
	Argv []string `json:"argv"`
	Ini  string   `json:"ini"`
}

type env struct {
	cfg      Config
	argsFile string
	mu       sync.Mutex
	events   []Event
	seen     map[string]bool // probe file names in TempBase\tuner-*\ seen after each probe
}

// noteProbeFiles records the files in the run's probe folder (called from OnEvent).
func (e *env) noteProbeFiles() {
	ms, _ := filepath.Glob(filepath.Join(e.cfg.TempBase, "tuner-*", "*"))
	e.mu.Lock()
	defer e.mu.Unlock()
	for _, m := range ms {
		e.seen[filepath.Base(m)] = true
	}
}

func (e *env) sawProbeFile(name string) bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.seen[name]
}

// noProbeFolders fails when a run left its probe folder behind.
func (e *env) noProbeFolders(t *testing.T) {
	t.Helper()
	if ms, _ := filepath.Glob(filepath.Join(e.cfg.TempBase, "tuner-*")); len(ms) != 0 {
		t.Fatalf("probe folders left: %v", ms)
	}
}

func (e *env) types() map[string]bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	m := map[string]bool{}
	for _, ev := range e.events {
		m[ev.Type] = true
	}
	return m
}

var iniKey = regexp.MustCompile(`(?m)^([a-z-]+) = (.*)$`)

func iniMap(s string) map[string]string {
	m := map[string]string{}
	for _, x := range iniKey.FindAllStringSubmatch(s, -1) {
		m[x[1]] = x[2]
	}
	return m
}

// launches returns the ini options of every fake-server start.
func (e *env) launches(t *testing.T) []map[string]string {
	t.Helper()
	f, err := os.Open(e.argsFile)
	if os.IsNotExist(err) {
		return nil
	} else if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	var out []map[string]string
	sc := bufio.NewScanner(f)
	sc.Buffer(nil, 1<<20)
	for sc.Scan() {
		var r launchRec
		if err := json.Unmarshal(sc.Bytes(), &r); err != nil {
			t.Fatal(err)
		}
		out = append(out, iniMap(r.Ini))
	}
	return out
}

func setup(t *testing.T, kv ...string) *env {
	t.Helper()
	dir := t.TempDir()
	models := filepath.Join(dir, "models")
	os.MkdirAll(models, 0o755)
	os.WriteFile(filepath.Join(models, "x.ninfer"), []byte("x"), 0o644)
	e := &env{argsFile: filepath.Join(dir, "args.jsonl"), seen: map[string]bool{}}
	e.cfg = Config{
		ServeExe: testsrv.Exe(), ModelsDir: models, TempBase: filepath.Join(dir, "tmp"),
		Env:     testsrv.Env(append([]string{"FAKE_ARGS_FILE=" + e.argsFile, "FAKE_CTX_TRAIN=131072", "FAKE_DELAY_MS=10"}, kv...)...),
		Timeout: 20 * time.Second, Version: "test", KillGrace: 2 * time.Second,
		GPUs: func(context.Context) ([]gpu.GPU, error) {
			return []gpu.GPU{{Index: 0, Name: "Fake GPU", TotalMiB: 16000, FreeMiB: 15000, UsedMiB: 1000, Driver: "1"}}, nil
		},
		OnEvent: func(ev Event) {
			if ev.Type == EvProbe || ev.Type == EvProbeStart {
				e.noteProbeFiles()
			}
			e.mu.Lock()
			e.events = append(e.events, ev)
			e.mu.Unlock()
		},
	}
	return e
}

func base() config.Profile {
	p := config.NewProfile("base", "x.ninfer")
	p.Name = "Base"
	p.Options = map[string]any{"model-id": "x", "max-context": 8192, "spec": "dspark"}
	return p
}

func ip(n int) *int { return &n }

func noBench() *Bench { return &Bench{Enabled: false} }

func kindOf(err error) string {
	var te *Error
	if errors.As(err, &te) {
		return te.Kind
	}
	return ""
}

func TestBinarySearchAndBench(t *testing.T) {
	e := setup(t, "FAKE_FIT_CONTEXT=50000", "FAKE_DECODE=150")
	r, err := Run(context.Background(), e.cfg, base(), Options{Bench: &Bench{Enabled: true, Requests: 3, MaxTokens: 64}})
	if err != nil {
		t.Fatal(err)
	}
	var got [][2]any
	for _, p := range r.Probes {
		got = append(got, [2]any{p.Context, p.OK})
	}
	want := [][2]any{{16384, true}, {131072, false}, {73728, false}, {40960, true}, {57344, false}, {49152, true}}
	if !slices.Equal(got, want) {
		t.Fatalf("probes %v, want %v", got, want)
	}
	if r.CtxTrain != 131072 || r.Cap != 131072 || r.MaxContext != 49152 || r.RecommendedContext != 40960 || r.Spec != "dspark" {
		t.Fatalf("result %+v", r)
	}
	if r.GPU == nil || *r.GPU != (GPUInfo{Index: 0, Name: "Fake GPU", TotalMiB: 16000, UsedBeforeMiB: 1000}) {
		t.Fatalf("gpu %+v", r.GPU)
	}
	if r.Bench == nil || len(r.Bench.DecodeTokS) != 3 || r.Bench.Error != "" {
		t.Fatalf("bench %+v", r.Bench)
	}
	if r.DecodeTokS == nil || *r.DecodeTokS < 150 || *r.DecodeTokS > 152 {
		t.Fatalf("decode %v", r.DecodeTokS)
	}
	if r.FreeAfterStartMiB == nil || *r.FreeAfterStartMiB != float64(50+(50000-40960+16)/32) {
		t.Fatalf("free %v", r.FreeAfterStartMiB)
	}
	if r.FinishedAt == nil || r.Probes[1].ShortMiB == nil {
		t.Fatalf("finishedAt / shortMiB missing: %+v", r)
	}
	// 6 probes + 1 bench launch, each with its own launch file, the probed context and structured output
	ls := e.launches(t)
	var ctxs []int
	for _, l := range ls {
		n, _ := strconv.Atoi(l["max-context"])
		ctxs = append(ctxs, n)
		if l["structured-output"] != "true" || l["spec"] != "dspark" || l["model-id"] != "x" {
			t.Fatalf("launch %v", l)
		}
	}
	if !slices.Equal(ctxs, []int{16384, 131072, 73728, 40960, 57344, 49152, 40960}) {
		t.Fatalf("launch contexts %v", ctxs)
	}
	if !e.sawProbeFile("tuner-57344.ini") {
		t.Fatal("no probe file tuner-57344.ini in the run's folder during the run")
	}
	e.noProbeFolders(t)
	if _, err := os.Stat(e.cfg.TempBase); !os.IsNotExist(err) {
		t.Fatalf("empty temp base not removed: %v", err)
	}
	ty := e.types()
	for _, x := range []string{EvStarted, EvProbeStart, EvProbe, EvFound, EvBenchStart, EvBench, EvDone, EvLog} {
		if !ty[x] {
			t.Errorf("no %s event", x)
		}
	}
}

func TestEverythingFits(t *testing.T) {
	e := setup(t)
	r, err := Run(context.Background(), e.cfg, base(), Options{Bench: noBench(), MaxContext: 65536, MarginSteps: ip(0)})
	if err != nil {
		t.Fatal(err)
	}
	if len(r.Probes) != 2 || !r.Probes[0].OK || !r.Probes[1].OK || r.Probes[1].Context != 65536 {
		t.Fatalf("probes %+v", r.Probes)
	}
	if r.MaxContext != 65536 || r.RecommendedContext != 65536 || r.DecodeTokS != nil || r.Bench != nil {
		t.Fatalf("result %+v", r)
	}
	if r.FreeAfterStartMiB == nil || *r.FreeAfterStartMiB != 479.8 {
		t.Fatalf("free from the probe at the recommended context: %v", r.FreeAfterStartMiB)
	}
}

func TestTargetGranularityConcurrency(t *testing.T) {
	e := setup(t, "FAKE_FIT_CONTEXT=30000")
	r, err := Run(context.Background(), e.cfg, base(), Options{Target: TargetMaxContext, Granularity: 4096,
		MaxContext: 40000, MaxConcurrency: 2, Bench: noBench()})
	if err != nil {
		t.Fatal(err)
	}
	if r.Spec != "none" || r.MaxContext != 28672 || r.MaxConcurrency != 2 {
		t.Fatalf("result %+v", r)
	}
	for _, p := range r.Probes {
		if p.Context%4096 != 0 {
			t.Fatalf("probe off grid: %d", p.Context)
		}
	}
	for _, l := range e.launches(t) {
		if l["spec"] != "none" || l["max-concurrency"] != "2" {
			t.Fatalf("launch %v", l)
		}
	}
}

func TestEffectiveSpec(t *testing.T) {
	const qwen = "swift-1.5-qwen3.8-27b-gsq-rco-iq3s.ninfer"
	cases := []struct {
		o     Options
		cur   any
		want  string
		model string
	}{
		{Options{}, "dspark", "dspark", ""},
		{Options{}, nil, "", ""},
		{Options{Target: TargetFast}, nil, DefaultSpec, ""},
		{Options{Target: TargetFast}, "none", DefaultSpec, ""},
		{Options{Target: TargetFast}, "mtp", "mtp", ""},
		{Options{Target: TargetFast}, nil, "mtp", qwen}, // Qwen3.5-core has no DSpark drafter
		{Options{Target: TargetFast}, "none", "mtp", qwen},
		{Options{Target: TargetFast}, nil, "dspark", "Inkling-2-Mini.ninfer"},
		{Options{Target: TargetMaxContext}, "dspark", "none", ""},
		{Options{Target: TargetMaxContext, Spec: "mtp"}, "dspark", "mtp", ""},
	}
	for _, c := range cases {
		opts := map[string]any{}
		if c.cur != nil {
			opts["spec"] = c.cur
		}
		if got := c.o.EffectiveSpec(c.model, opts); got != c.want {
			t.Errorf("%+v with %v: %q, want %q", c.o, c.cur, got, c.want)
		}
	}
}

func TestDoesNotFit(t *testing.T) {
	e := setup(t, "FAKE_FIT_CONTEXT=1000")
	_, err := Run(context.Background(), e.cfg, base(), Options{Bench: noBench()})
	var te *Error
	if !errors.As(err, &te) || te.Kind != KindDoesNotFit || te.Partial == nil || len(te.Partial.Probes) != 1 {
		t.Fatalf("err %v", err)
	}
	if !strings.Contains(te.Message, "MiB short") || !strings.Contains(te.Message, "kv-dtype") {
		t.Fatalf("message %q", te.Message)
	}
	if !e.types()[EvFailed] {
		t.Fatal("no failed event")
	}
	e.noProbeFolders(t)
}

func TestProbeFailure(t *testing.T) {
	e := setup(t, "FAKE_MODE=fatal")
	_, err := Run(context.Background(), e.cfg, base(), Options{})
	if kindOf(err) != KindProbeFailed || !regexp.MustCompile(`cannot open model`).MatchString(err.Error()) {
		t.Fatalf("err %v", err)
	}
	e.noProbeFolders(t)
}

// §3.6: option warnings do not stop the tuner, errors do.
func TestWarningsDoNotStop(t *testing.T) {
	e := setup(t)
	p := base()
	p.Options["prefill-chunk"], p.Options["kv-dtype"] = 100, "fp99"
	if _, err := Run(context.Background(), e.cfg, p, Options{Bench: noBench(), MaxContext: 65536}); err != nil {
		t.Fatal(err)
	}
	p.Options["port"] = 1
	if _, err := Run(context.Background(), e.cfg, p, Options{Bench: noBench()}); err == nil || !regexp.MustCompile(`"port" is set by`).MatchString(err.Error()) {
		t.Fatalf("err %v", err)
	}
}

// Probe files never go to the config launch folder; leftovers of a crashed run are removed,
// other entries of the temp base stay.
func TestRemoveLeftovers(t *testing.T) {
	base := t.TempDir()
	for _, d := range []string{"tuner-123", "tuner-abc"} {
		os.MkdirAll(filepath.Join(base, d), 0o755)
		os.WriteFile(filepath.Join(base, d, "tuner-16384.ini"), []byte("x"), 0o644)
	}
	os.MkdirAll(filepath.Join(base, "other"), 0o755)
	os.WriteFile(filepath.Join(base, "tuner-file.txt"), []byte("x"), 0o644)
	if failed := RemoveLeftovers(base); len(failed) != 0 {
		t.Fatalf("failed %v", failed)
	}
	es, _ := os.ReadDir(base)
	var names []string
	for _, e := range es {
		names = append(names, e.Name())
	}
	if !slices.Equal(names, []string{"other", "tuner-file.txt"}) {
		t.Fatalf("left %v", names)
	}
	if failed := RemoveLeftovers(filepath.Join(base, "missing")); len(failed) != 0 {
		t.Fatalf("missing base: %v", failed)
	}
}

func TestMissingDrafterMessage(t *testing.T) {
	e := setup(t, "FAKE_MODE=no-drafter")
	_, err := Run(context.Background(), e.cfg, base(), Options{})
	if kindOf(err) != KindProbeFailed || !strings.Contains(err.Error(), "the model has no dspark drafter") {
		t.Fatalf("err %v", err)
	}
}

// Fast on a Qwen3.5-core model picks MTP with ninfer's draft count; a set draft-tokens is kept.
func TestFastOnQwenUsesMTP(t *testing.T) {
	e := setup(t, "FAKE_FIT_CONTEXT=16384")
	os.WriteFile(filepath.Join(e.cfg.ModelsDir, "qwen3.8-27b.ninfer"), []byte("x"), 0o644)
	p := base()
	p.Model, p.Options["spec"] = "qwen3.8-27b.ninfer", "none"
	r, err := Run(context.Background(), e.cfg, p, Options{Target: TargetFast, Bench: noBench()})
	if err != nil || r.Spec != "mtp" {
		t.Fatalf("%+v %v", r, err)
	}
	for _, l := range e.launches(t) {
		if l["spec"] != "mtp" || l["draft-tokens"] != "3" {
			t.Fatalf("launch %v", l)
		}
	}
	e = setup(t, "FAKE_FIT_CONTEXT=16384")
	os.WriteFile(filepath.Join(e.cfg.ModelsDir, "qwen3.8-27b.ninfer"), []byte("x"), 0o644)
	p.Options["draft-tokens"] = 5
	if _, err := Run(context.Background(), e.cfg, p, Options{Target: TargetFast, Bench: noBench()}); err != nil {
		t.Fatal(err)
	}
	if l := e.launches(t)[0]; l["draft-tokens"] != "5" {
		t.Fatalf("launch %v", l)
	}
}

func TestCancelDuringProbe(t *testing.T) {
	e := setup(t, "FAKE_MODE=hang")
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	errc := make(chan error, 1)
	go func() {
		_, err := Run(ctx, e.cfg, base(), Options{})
		errc <- err
	}()
	deadline := time.Now().Add(10 * time.Second)
	for !e.types()[EvProbeStart] {
		if time.Now().After(deadline) {
			t.Fatal("no probe started")
		}
		time.Sleep(20 * time.Millisecond)
	}
	time.Sleep(200 * time.Millisecond)
	if ms, _ := filepath.Glob(filepath.Join(e.cfg.TempBase, "tuner-*", "tuner-*.ini")); len(ms) != 1 {
		t.Fatalf("probe files during the run: %v", ms)
	}
	t0 := time.Now()
	cancel()
	select {
	case err := <-errc:
		if kindOf(err) != KindCancelled {
			t.Fatalf("err %v", err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("cancel did not stop the run")
	}
	if d := time.Since(t0); d > 5*time.Second {
		t.Fatalf("cancel took %s", d)
	}
	e.noProbeFolders(t)
}

func TestCancelDuringBench(t *testing.T) {
	e := setup(t)
	ctx, cancel := context.WithCancel(context.Background())
	var once sync.Once
	e.cfg.OnEvent = func(ev Event) {
		if ev.Type == EvBenchStart {
			once.Do(cancel)
		}
	}
	_, err := Run(ctx, e.cfg, base(), Options{MaxContext: 16384, Bench: &Bench{Enabled: true, Requests: 5}})
	if kindOf(err) != KindCancelled {
		t.Fatalf("err %v", err)
	}
	e.noProbeFolders(t)
}

func TestInvalidOptions(t *testing.T) {
	e := setup(t)
	for _, o := range []Options{
		{Granularity: 1000},
		{MinContext: 32768, MaxContext: 16384},
		{MarginSteps: ip(-1)},
		{Target: "slow"},
		{MaxConcurrency: 65},
		{Bench: &Bench{Enabled: true, Requests: 50}},
	} {
		if _, err := Run(context.Background(), e.cfg, base(), o); kindOf(err) != KindInvalid {
			t.Errorf("%+v: %v", o, err)
		}
	}
}

func TestProfileFromResult(t *testing.T) {
	fin := time.Date(2026, 12, 2, 10, 0, 0, 0, time.UTC)
	free, dec := 600.4, 157.3
	r := &Result{Spec: "none", RecommendedContext: 139264, MaxContext: 147456, MarginSteps: 1, Granularity: 8192,
		FreeAfterStartMiB: &free, DecodeTokS: &dec, Probes: make([]Probe, 3), FinishedAt: &fin,
		GPU: &GPUInfo{Name: "RTX", TotalMiB: 16303, UsedBeforeMiB: 700}}
	b := base()
	b.Notes = "n"
	p := ProfileFromResult(b, r, "tuned", "Tuned")
	if p.ID != "tuned" || p.Name != "Tuned" || p.Source != config.SourceTuner || p.Notes != "n" || p.Model != "x.ninfer" {
		t.Fatalf("profile %+v", p)
	}
	if p.Options["max-context"] != 139264 || p.Options["spec"] != "none" || p.Options["model-id"] != "x" {
		t.Fatalf("options %v", p.Options)
	}
	if b.Options["spec"] != "dspark" || b.Options["max-context"] != 8192 {
		t.Fatal("base mutated")
	}
	want := config.Measured{GPU: "RTX", VRAMTotalMiB: 16303, VRAMUsedBeforeMiB: 700, MaxContext: 147456,
		RecommendedContext: 139264, Probes: 3, FreeAfterStartMiB: 600, DecodeTokS: 157.3, At: "2026-12-02T10:00:00Z"}
	if p.Measured == nil || *p.Measured != want {
		t.Fatalf("measured %+v", p.Measured)
	}
	if err := p.Validate(); err != nil {
		t.Fatal(err)
	}
}

// The tuner keeps the profile's vision options in every probe and in the saved profile (§5.5).
func TestKeepsVisionOptions(t *testing.T) {
	e := setup(t, "FAKE_FIT_CONTEXT=16384")
	os.WriteFile(filepath.Join(e.cfg.ModelsDir, "qwen3.8-27b.ninfer"), []byte("x"), 0o644)
	p := base()
	p.Model = "qwen3.8-27b.ninfer"
	p.Options["spec"] = "none"
	p.Options["vision"], p.Options["vision-residency"], p.Options["vision-max-merged"] = true, "cpu", 512
	r, err := Run(context.Background(), e.cfg, p, Options{Target: TargetMaxContext, Bench: noBench()})
	if err != nil {
		t.Fatal(err)
	}
	ls := e.launches(t)
	if len(ls) == 0 {
		t.Fatal("no probes")
	}
	for _, l := range ls {
		if l["vision"] != "true" || l["vision-residency"] != "cpu" || l["vision-max-merged"] != "512" {
			t.Fatalf("launch %v", l)
		}
	}
	np := ProfileFromResult(p, r, "tuned", "Tuned")
	if np.Options["vision"] != true || np.Options["vision-residency"] != "cpu" || np.Options["vision-max-merged"] != 512 {
		t.Fatalf("options %v", np.Options)
	}
	if np.Measured == nil || np.Measured.Vision != "cpu" {
		t.Fatalf("measured %+v", np.Measured)
	}
}

// Tuner probes keep ngram-table, written as an absolute path (§3.3, Stage 20.3).
// Stage 20.4: Flash-Next (Qwen4) has an MTP drafter, no DSpark one.
func TestDefaultSpecForFlashNext(t *testing.T) {
	dir := t.TempDir()
	q := memtest.Write(t, dir, "Model-X.ninfer", memtest.Qwen4Model(248320, 3, 8, false))
	if s := DefaultSpecFor(q); s != "mtp" {
		t.Fatalf("%q", s)
	}
	if s := DefaultSpecFor(filepath.Join(dir, "Inkling-2-Mini.ninfer")); s != DefaultSpec {
		t.Fatalf("%q", s)
	}
	if n := DraftTokensFor(q); n != 1 {
		t.Fatalf("draft tokens %d", n)
	}
	if n := DraftTokensFor(filepath.Join(dir, "qwen3.8-27b.ninfer")); n != DefaultMTPDraftTokens {
		t.Fatalf("draft tokens %d", n)
	}
}

func TestKeepsNgramTable(t *testing.T) {
	e := setup(t, "FAKE_FIT_CONTEXT=16384")
	memtest.Write(t, e.cfg.ModelsDir, "Qwen4.ninfer", memtest.Qwen4Model(248320, 3, 8, false))
	memtest.Write(t, e.cfg.ModelsDir, "table.ninfer", memtest.NgramTable(248320, 3, 8))
	p := base()
	p.Model = "Qwen4.ninfer"
	p.Options["spec"] = "none"
	p.Options["ngram-table"] = "table.ninfer"
	r, err := Run(context.Background(), e.cfg, p, Options{Target: TargetMaxContext, Bench: noBench()})
	if err != nil {
		t.Fatal(err)
	}
	ls := e.launches(t)
	if len(ls) == 0 {
		t.Fatal("no probes")
	}
	want := filepath.Join(e.cfg.ModelsDir, "table.ninfer")
	for _, l := range ls {
		if l["ngram-table"] != want {
			t.Fatalf("launch %v", l)
		}
	}
	if np := ProfileFromResult(p, r, "tuned", "Tuned"); np.Options["ngram-table"] != "table.ninfer" {
		t.Fatalf("options %v", np.Options)
	}
}

// measured.vision records the residency the tuner ran with (§5.5, Stage 13.5).
func TestMeasuredVision(t *testing.T) {
	r := &Result{RecommendedContext: 8192, MaxContext: 8192}
	for _, c := range []struct {
		opts map[string]any
		want string
	}{
		{map[string]any{}, ""},
		{map[string]any{"vision": false, "vision-residency": "overlay"}, ""},
		{map[string]any{"vision": true, "vision-residency": "overlay"}, "overlay"},
		{map[string]any{"vision": true}, "cpu"},
		{map[string]any{"vision": "true", "vision-residency": ""}, "cpu"},
		{map[string]any{"vision": true, "vision-residency": "resident"}, "resident"},
	} {
		b := base()
		for k, v := range c.opts {
			b.Options[k] = v
		}
		if got := ProfileFromResult(b, r, "t", "T").Measured.Vision; got != c.want {
			t.Errorf("%v: got %q, want %q", c.opts, got, c.want)
		}
	}
}
