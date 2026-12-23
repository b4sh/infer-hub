// Package tuner is the parameter assistant: it finds the largest context that fits on this
// GPU by probe launches (binary search on a token grid), optionally measures decode speed at the
// recommended context and turns the result into a profile.
//
// Every probe runs its own supervisor on a spare port with its own launch file and step-down off.
package tuner

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"io"
	"math"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"

	"infer-hub/internal/config"
	"infer-hub/internal/engine"
	"infer-hub/internal/gpu"
	"infer-hub/internal/logparse"
	"infer-hub/internal/ports"
	"infer-hub/internal/supervisor"
)

// Targets (what they mean is the engine's, engine.TunePlan).
const (
	TargetKeep       = engine.TargetKeep
	TargetFast       = engine.TargetFast
	TargetMaxContext = engine.TargetMaxContext
)

// Defaults.
const (
	DefaultGranularity   = 8192
	DefaultMinContext    = 16384
	DefaultCap           = 262144 // when the server does not report its training context
	DefaultMarginSteps   = 1
	DefaultBenchRequests = 3
	DefaultBenchTokens   = 256
	benchWait            = 120 * time.Second
)

// BenchPrompt is the fixed prompt of the benchmark.
const BenchPrompt = "Write a detailed story about a lighthouse keeper who finds a message in a bottle."

// Error kinds.
const (
	KindInvalid     = "invalid"      // bad options
	KindDoesNotFit  = "does-not-fit" // the minimum context does not start
	KindProbeFailed = "probe-failed" // a probe failed for another reason than OOM
	KindCancelled   = "cancelled"
)

// Error is a tuner failure; Partial holds what was found until then.
type Error struct {
	Kind    string  `json:"kind"`
	Message string  `json:"message"`
	Partial *Result `json:"-"`
}

func (e *Error) Error() string { return e.Message }

// Bench configures the benchmark.
type Bench struct {
	Enabled   bool `json:"enabled"`
	Requests  int  `json:"requests"`  // 0 = DefaultBenchRequests
	MaxTokens int  `json:"maxTokens"` // 0 = DefaultBenchTokens
}

// Options of one run. Zero values mean the defaults.
type Options struct {
	Target         string `json:"target"`         // TargetKeep / TargetFast / TargetMaxContext
	Spec           string `json:"spec"`           // explicit spec value; wins over Target
	MaxConcurrency int    `json:"maxConcurrency"` // > 0 sets the parallel requests
	Granularity    int    `json:"granularity"`    // multiple of 128
	MinContext     int    `json:"minContext"`
	MaxContext     int    `json:"maxContext"`  // cap; 0 = the model's training context
	MarginSteps    *int   `json:"marginSteps"` // nil = DefaultMarginSteps
	Bench          *Bench `json:"bench"`       // nil = enabled with defaults
}

// Probe is one launch.
type Probe struct {
	Context  int      `json:"context"`
	OK       bool     `json:"ok"`
	FreeMiB  *float64 `json:"freeMiB,omitempty"`
	ShortMiB *int     `json:"shortMiB,omitempty"`
	CtxTrain int      `json:"ctxTrain,omitempty"`
	// AtRequest: the server started, but its first prompt did not fit.
	AtRequest bool  `json:"atRequest,omitempty"`
	MS        int64 `json:"ms"`
}

// GPUInfo is the device the run used.
type GPUInfo struct {
	Index         int    `json:"index"`
	Name          string `json:"name"`
	TotalMiB      int    `json:"totalMiB"`
	UsedBeforeMiB int    `json:"usedBeforeMiB"`
}

// BenchResult is the benchmark outcome.
type BenchResult struct {
	Context    int       `json:"context"`
	DecodeTokS []float64 `json:"decodeTokS"`
	FreeMiB    *float64  `json:"freeMiB,omitempty"`
	Error      string    `json:"error,omitempty"`
}

// Result of a run.
type Result struct {
	BaseProfileID      string       `json:"baseProfileId"`
	Spec               string       `json:"spec"`
	MaxConcurrency     int          `json:"maxConcurrency,omitempty"`
	Granularity        int          `json:"granularity"`
	MinContext         int          `json:"minContext"`
	Cap                int          `json:"cap"`
	CtxTrain           int          `json:"ctxTrain"`
	Slots              int          `json:"slots,omitempty"` // > 1: the parallel requests share the context
	MaxContext         int          `json:"maxContext"`
	RecommendedContext int          `json:"recommendedContext"`
	MarginSteps        int          `json:"marginSteps"`
	Probes             []Probe      `json:"probes"`
	FreeAfterStartMiB  *float64     `json:"freeAfterStartMiB,omitempty"`
	DecodeTokS         *float64     `json:"decodeTokS,omitempty"`
	Bench              *BenchResult `json:"bench,omitempty"`
	GPU                *GPUInfo     `json:"gpu,omitempty"`
	StartedAt          time.Time    `json:"startedAt"`
	FinishedAt         *time.Time   `json:"finishedAt,omitempty"`

	// Save is what the saved profile changes in the base profile's options besides the context
	// (engine.TunePlan.Save).
	Save map[string]any `json:"-"`
}

func (r *Result) clone() *Result {
	c := *r
	c.Probes = append([]Probe{}, r.Probes...)
	if r.Bench != nil {
		b := *r.Bench
		b.DecodeTokS = append([]float64{}, r.Bench.DecodeTokS...)
		c.Bench = &b
	}
	return &c
}

// Event types.
const (
	EvStarted     = "tuner-started"      // GPU
	EvProbeStart  = "tuner-probe-start"  // Context
	EvProbe       = "tuner-probe"        // Probe
	EvFound       = "tuner-found"        // MaxContext, Context (recommended)
	EvBenchStart  = "tuner-bench-start"  // Context, N (requests)
	EvBench       = "tuner-bench"        // N (1-based), DecodeTokS
	EvBenchFailed = "tuner-bench-failed" // Message
	EvLog         = "tuner-log"          // Line
	EvDone        = "tuner-done"         // Result
	EvFailed      = "tuner-failed"       // Kind, Message, Result (partial)
)

// Event is one progress message.
type Event struct {
	Type       string    `json:"type"`
	At         time.Time `json:"at"`
	GPU        *GPUInfo  `json:"gpu,omitempty"`
	Context    int       `json:"context,omitempty"`
	MaxContext int       `json:"maxContext,omitempty"`
	N          int       `json:"n,omitempty"`
	DecodeTokS float64   `json:"decodeTokS,omitempty"`
	Probe      *Probe    `json:"probe,omitempty"`
	Line       string    `json:"line,omitempty"`
	Kind       string    `json:"kind,omitempty"`
	Message    string    `json:"message,omitempty"`
	Result     *Result   `json:"result,omitempty"`
}

// Config is what a Tuner needs from the app.
type Config struct {
	// ServeExe is the exe of the profile's engine; Python and Prepare as in supervisor.Request
	// (Prepare runs once, before the first probe).
	ServeExe  string
	Python    string
	Prepare   func(ctx context.Context, log func(string)) (python string, err error)
	ModelsDir string
	// TempBase holds the per-run probe folders (tuner-<random>\); "" = DefaultTempBase().
	// The run's folder is removed when Run returns.
	TempBase  string
	Env       []string      // server environment (nil = inherit)
	Timeout   time.Duration // per probe; 0 = supervisor.DefaultTimeout
	Version   string
	KillGrace time.Duration
	// GPUs lists the devices; nil = nvidia-smi. An error is not fatal (no GPU info).
	GPUs    func(ctx context.Context) ([]gpu.GPU, error)
	OnEvent func(Event)
}

// Tuner runs one tuning at a time (Run is not meant to be called concurrently).
type Tuner struct {
	cfg  Config
	opts Options
	base config.Profile
	eng  engine.Engine
	plan engine.TunePlan
	res  *Result
	port int
	gran int
	dir  string // this run's probe folder
}

func (t *Tuner) emit(e Event) {
	if t.cfg.OnEvent == nil {
		return
	}
	e.At = time.Now()
	defer func() { recover() }()
	t.cfg.OnEvent(e)
}

func floorTo(n, g int) int { return n / g * g }
func ceilTo(n, g int) int  { return (n + g - 1) / g * g }

// Normalize fills defaults and checks the options.
func (o Options) Normalize() (Options, error) {
	if o.Granularity == 0 {
		o.Granularity = DefaultGranularity
	}
	if o.MinContext == 0 {
		o.MinContext = DefaultMinContext
	}
	if o.MarginSteps == nil {
		m := DefaultMarginSteps
		o.MarginSteps = &m
	}
	if o.Bench == nil {
		o.Bench = &Bench{Enabled: true}
	}
	b := *o.Bench
	if b.Requests == 0 {
		b.Requests = DefaultBenchRequests
	}
	if b.MaxTokens == 0 {
		b.MaxTokens = DefaultBenchTokens
	}
	o.Bench = &b
	switch {
	case o.Granularity < 128 || o.Granularity%128 != 0:
		return o, errors.New("granularity must be a positive multiple of 128")
	case o.MinContext < 0:
		return o, errors.New("minContext must be positive")
	case o.MaxContext < 0 || (o.MaxContext > 0 && o.MaxContext < ceilTo(o.MinContext, o.Granularity)):
		return o, errors.New("maxContext is below minContext")
	case *o.MarginSteps < 0:
		return o, errors.New("marginSteps must be >= 0")
	case b.Requests < 1 || b.Requests > 20:
		return o, errors.New("bench requests must be 1..20")
	case b.MaxTokens < 1:
		return o, errors.New("bench maxTokens must be positive")
	case o.MaxConcurrency < 0 || o.MaxConcurrency > 64:
		return o, errors.New("maxConcurrency must be 0..64")
	}
	switch o.Target {
	case TargetKeep, TargetFast, TargetMaxContext:
	default:
		return o, fmt.Errorf("target must be %q or %q", TargetFast, TargetMaxContext)
	}
	return o, nil
}

// Plan checks the options for profile p and gives the engine's plan of the run. Callers that start
// Run in the background call it first: Run returns its error without an event.
func Plan(p *config.Profile, modelsDir string, opts Options) (Options, engine.TunePlan, error) {
	o, err := opts.Normalize()
	if err != nil {
		return o, engine.TunePlan{}, err
	}
	plan := engine.ForProfile(p).TunePlan(p, modelsDir, engine.TuneRequest{Target: o.Target, Spec: o.Spec, Parallel: o.MaxConcurrency})
	plan.Slots = max(1, plan.Slots)
	if plan.WarmUp && plan.Slots > 1 { // the warm-up prompt and image must fit one slot
		least := ceilTo(plan.Slots*warmUpSlot, o.Granularity)
		if o.MaxContext > 0 && o.MaxContext < least {
			return o, plan, fmt.Errorf("maxContext must be at least %d: %d parallel requests share it, %d tokens each", least, plan.Slots, warmUpSlot)
		}
		o.MinContext = max(o.MinContext, least)
	}
	return o, plan, nil
}

// Run tunes profile p. Cancel ctx to stop (error kind "cancelled"); the running probe is killed.
// On failure the returned *Error carries the partial result.
func Run(ctx context.Context, cfg Config, p config.Profile, opts Options) (*Result, error) {
	o, plan, err := Plan(&p, cfg.ModelsDir, opts)
	if err != nil {
		return nil, &Error{Kind: KindInvalid, Message: err.Error()}
	}
	t := &Tuner{cfg: cfg, opts: o, base: p, gran: o.Granularity, eng: engine.ForProfile(&p), plan: plan}
	t.res = &Result{BaseProfileID: p.ID, Spec: t.plan.Spec, MaxConcurrency: o.MaxConcurrency, Granularity: o.Granularity,
		MinContext: ceilTo(o.MinContext, o.Granularity), MarginSteps: *o.MarginSteps, Probes: []Probe{},
		CtxTrain: t.plan.CtxTrain, Save: t.plan.Save, StartedAt: time.Now()}
	if t.plan.Slots > 1 {
		t.res.Slots = t.plan.Slots
	}
	baseDir := cfg.TempBase
	if baseDir == "" {
		baseDir = DefaultTempBase()
	}
	if err := os.MkdirAll(baseDir, 0o755); err != nil {
		return t.fail(KindProbeFailed, "cannot make the probe folder: "+err.Error())
	}
	dir, err := os.MkdirTemp(baseDir, tempPrefix)
	if err != nil {
		return t.fail(KindProbeFailed, "cannot make the probe folder: "+err.Error())
	}
	defer func() {
		os.RemoveAll(dir)  // a locked leftover is removed by RemoveLeftovers at the next app start
		os.Remove(baseDir) // only when empty
	}()
	t.dir = dir
	return t.run(ctx)
}

const tempPrefix = "tuner-"

// DefaultTempBase is %TEMP%\infer-hub.
func DefaultTempBase() string { return filepath.Join(os.TempDir(), "infer-hub") }

// RemoveLeftovers removes the tuner-* folders in base ("" = DefaultTempBase()) that a crashed
// run left; other entries stay. Call it only when no tuner runs. It returns the names it could
// not remove.
func RemoveLeftovers(base string) (failed []string) {
	if base == "" {
		base = DefaultTempBase()
	}
	es, _ := os.ReadDir(base)
	for _, e := range es {
		if e.IsDir() && strings.HasPrefix(e.Name(), tempPrefix) {
			if err := os.RemoveAll(filepath.Join(base, e.Name())); err != nil {
				failed = append(failed, e.Name())
			}
		}
	}
	return failed
}

func (t *Tuner) fail(kind, msg string) (*Result, error) {
	part := t.res.clone()
	t.emit(Event{Type: EvFailed, Kind: kind, Message: msg, Result: part})
	return nil, &Error{Kind: kind, Message: msg, Partial: part}
}

func (t *Tuner) run(ctx context.Context) (*Result, error) {
	t.res.GPU = t.gpuInfo(ctx)
	t.emit(Event{Type: EvStarted, GPU: t.res.GPU})

	port, err := spare()
	if err != nil {
		return t.fail(KindProbeFailed, "no free port for the probes: "+err.Error())
	}
	t.port = port
	g, minC := t.gran, t.res.MinContext

	// 1. the minimum must fit; it also tells the model's training context
	first, err := t.probe(ctx, minC, t.res.CtxTrain == 0)
	if err != nil {
		return t.failErr(err)
	}
	if !first.OK {
		msg := fmt.Sprintf("the model does not start even with %d tokens of context", minC)
		if first.ShortMiB != nil {
			msg += fmt.Sprintf(" (%d MiB short)", *first.ShortMiB)
		}
		return t.fail(KindDoesNotFit, msg+"; "+t.plan.Hint)
	}
	if t.res.CtxTrain == 0 {
		t.res.CtxTrain = first.CtxTrain
	}
	capRaw := t.opts.MaxContext
	if capRaw == 0 {
		capRaw = t.res.CtxTrain * t.plan.Slots
	}
	if capRaw == 0 {
		capRaw = DefaultCap
	}
	t.res.Cap = max(minC, floorTo(capRaw, g))

	// 2. binary search: lo fits, hi (0 = none yet) does not
	lo, hi := minC, 0
	if t.res.Cap > minC {
		top, err := t.probe(ctx, t.res.Cap, false)
		if err != nil {
			return t.failErr(err)
		}
		if top.OK {
			lo = t.res.Cap
		} else {
			hi = t.res.Cap
		}
	}
	for hi != 0 && hi-lo > g {
		mid := floorTo((lo+hi)/2, g)
		r, err := t.probe(ctx, mid, false)
		if err != nil {
			return t.failErr(err)
		}
		if r.OK {
			lo = mid
		} else {
			hi = mid
		}
	}
	t.res.MaxContext = lo
	t.res.RecommendedContext = max(minC, lo-t.res.MarginSteps*g)
	t.emit(Event{Type: EvFound, MaxContext: lo, Context: t.res.RecommendedContext})
	for _, p := range t.res.Probes {
		if p.OK && p.Context == t.res.RecommendedContext {
			t.res.FreeAfterStartMiB = p.FreeMiB
		}
	}

	// 3. benchmark at the recommended context
	if t.opts.Bench.Enabled {
		if ctx.Err() != nil {
			return t.fail(KindCancelled, "tuning cancelled")
		}
		b, err := t.bench(ctx, t.res.RecommendedContext)
		if err != nil {
			return t.failErr(err)
		}
		t.res.Bench = b
		if b.FreeMiB != nil {
			t.res.FreeAfterStartMiB = b.FreeMiB
		}
		if n := len(b.DecodeTokS); n > 0 {
			sum := 0.0
			for _, d := range b.DecodeTokS {
				sum += d
			}
			m := math.Round(sum/float64(n)*10) / 10
			t.res.DecodeTokS = &m
		}
	}
	now := time.Now()
	t.res.FinishedAt = &now
	out := t.res.clone()
	t.emit(Event{Type: EvDone, Result: out})
	return out, nil
}

func (t *Tuner) failErr(err error) (*Result, error) {
	var te *Error
	if errors.As(err, &te) {
		return t.fail(te.Kind, te.Message)
	}
	return t.fail(KindProbeFailed, err.Error())
}

// device is the GPU the probes use, as it is now; nil when unknown.
func (t *Tuner) device(ctx context.Context) *gpu.GPU {
	list := t.cfg.GPUs
	if list == nil {
		list = func(ctx context.Context) ([]gpu.GPU, error) { return gpu.List(ctx, "") }
	}
	gs, err := list(ctx)
	if err != nil {
		return nil
	}
	return gpu.Find(gs, gpu.Device(t.plan.Probe))
}

func (t *Tuner) gpuInfo(ctx context.Context) *GPUInfo {
	if g := t.device(ctx); g != nil {
		return &GPUInfo{Index: g.Index, Name: g.Name, TotalMiB: g.TotalMiB, UsedBeforeMiB: g.UsedMiB}
	}
	return nil
}

// freeMiB is the free VRAM of the running server: from its log (ninfer), else as the GPU has it now.
func (t *Tuner) freeMiB(ctx context.Context, sup *supervisor.Supervisor) *float64 {
	if r := sup.Status().Run; r != nil && r.FreeMiB != nil {
		return r.FreeMiB
	}
	if g := t.device(ctx); g != nil {
		f := float64(g.FreeMiB)
		return &f
	}
	return nil
}

func spare() (int, error) {
	ln, err := net.Listen("tcp", net.JoinHostPort(ports.Host, "0"))
	if err != nil {
		return 0, err
	}
	defer ln.Close()
	return ln.Addr().(*net.TCPAddr).Port, nil
}

// variant is the base profile at ctxTokens with step-down off.
func (t *Tuner) variant(ctxTokens int) config.Profile {
	p := t.base
	p.Options = map[string]any{}
	for k, v := range t.plan.Probe {
		p.Options[k] = v
	}
	p.Options[t.eng.ContextKey()] = ctxTokens
	p.ContextStepDown.Enabled = false
	return p
}

func (t *Tuner) newSupervisor(extra func(supervisor.Event)) *supervisor.Supervisor {
	s := supervisor.New(supervisor.Options{ServeExe: t.cfg.ServeExe, Env: t.cfg.Env, KillGrace: t.cfg.KillGrace,
		OnEvent: func(e supervisor.Event) {
			if e.Type == supervisor.EvLog {
				t.emit(Event{Type: EvLog, Line: e.Line})
			}
			if extra != nil {
				extra(e)
			}
		}})
	return s
}

// request is the probe's start; cancelling ctx kills the probe (also one not yet started).
func (t *Tuner) request(ctx context.Context, ctxTokens int) supervisor.Request {
	req := supervisor.Request{Ctx: ctx, Profile: t.variant(ctxTokens), ModelsDir: t.cfg.ModelsDir,
		IniPath: filepath.Join(t.dir, fmt.Sprintf("tuner-%d%s", ctxTokens, t.eng.LaunchExt())),
		Port:    t.port, Timeout: t.cfg.Timeout, Version: t.cfg.Version, Python: t.cfg.Python}
	if t.cfg.Prepare != nil {
		req.Prepare = func(ctx context.Context, log func(string)) (string, error) {
			py, err := t.cfg.Prepare(ctx, log)
			if err == nil {
				t.cfg.Python, t.cfg.Prepare = py, nil // Start returns only after this
			}
			return py, err
		}
	}
	return req
}

func cancelled() error { return &Error{Kind: KindCancelled, Message: "tuning cancelled"} }

// probe launches at ctxTokens. OOM is a result (OK false); anything else is an error.
func (t *Tuner) probe(ctx context.Context, ctxTokens int, wantMeta bool) (Probe, error) {
	if ctx.Err() != nil {
		return Probe{}, cancelled()
	}
	t.emit(Event{Type: EvProbeStart, Context: ctxTokens})
	t0 := time.Now()
	oom := make(chan struct{}, 1)
	sup := t.newSupervisor(func(e supervisor.Event) {
		if e.Type == supervisor.EvServer && e.Server != nil && e.Server.Kind == logparse.KindOOM {
			select {
			case oom <- struct{}{}:
			default:
			}
		}
	})
	rec := Probe{Context: ctxTokens}
	res, err := sup.Start(t.request(ctx, ctxTokens))
	if err == nil {
		rec.OK = true
		if t.plan.WarmUp {
			fits, err := t.warmUp(ctx, res.URL, ctxTokens, oom)
			if err != nil {
				sup.Stop()
				if ctx.Err() != nil {
					return Probe{}, cancelled()
				}
				return Probe{}, &Error{Kind: KindProbeFailed, Message: fmt.Sprintf("the test prompt at %d tokens failed: %v", ctxTokens, err)}
			}
			rec.OK, rec.AtRequest = fits, !fits
		}
		if rec.OK {
			rec.FreeMiB = t.freeMiB(ctx, sup)
		}
		if wantMeta {
			rec.CtxTrain = t.ctxTrain(ctx, res.URL)
		}
		sup.Stop()
	} else {
		var se *supervisor.Error
		errors.As(err, &se)
		if ctx.Err() != nil || (se != nil && se.Kind == supervisor.KindStopped) {
			return Probe{}, cancelled()
		}
		if se == nil || se.Kind != supervisor.KindOOM {
			kind := "error"
			if se != nil {
				kind = se.Kind
			}
			msg := fmt.Sprintf("probe at %d tokens failed (%s): %v", ctxTokens, kind, err)
			if t.plan.Explain != nil {
				if why := t.plan.Explain(err.Error()); why != "" {
					msg = why + ". " + msg
				}
			}
			return Probe{}, &Error{Kind: KindProbeFailed, Message: msg}
		}
		if se.OOM != nil {
			rec.ShortMiB = se.OOM.ShortMiB
		}
	}
	if ctx.Err() != nil { // cancelled while the probe was being stopped
		return Probe{}, cancelled()
	}
	rec.MS = time.Since(t0).Milliseconds()
	t.res.Probes = append(t.res.Probes, rec)
	r := rec
	t.emit(Event{Type: EvProbe, Probe: &r, Context: ctxTokens})
	return rec, nil
}

const (
	warmUpTokens = 3000 // more than llama-server's largest prompt batch (2048)
	warmUpSlot   = 4096 // smallest context per request that holds the prompt or the image
	warmUpPixels = 1024 // side of the test image
	warmUpWait   = 120 * time.Second
	oomLineWait  = 2 * time.Second // the log line may come after the connection breaks
)

// noMemoryRE: llama-server's answers for buffers it could not get ("failed to allocate compute pp
// buffers", §8 Stage 36).
var noMemoryRE = regexp.MustCompile(`(?i)failed to allocate|out of memory`)

// warmUp sends one prompt (and an image) to a started probe, for servers whose start does not
// prove the fit. It reports whether the server answered; false = out of memory.
func (t *Tuner) warmUp(ctx context.Context, url string, ctxTokens int, oom <-chan struct{}) (bool, error) {
	ctx, cancel := context.WithTimeout(ctx, warmUpWait)
	defer cancel()
	n := min(warmUpTokens, ctxTokens/t.plan.Slots/2)
	contents := []any{strings.Repeat("This line is here to fill the prompt.\n", n/9) + "Say hello."} // ~9 tokens a line
	if t.plan.WarmUpImage {
		contents = append(contents, []any{map[string]any{"type": "image_url", "image_url": map[string]string{"url": testImage(warmUpPixels)}},
			map[string]string{"type": "text", "text": "What is in the image?"}})
	}
	for _, c := range contents {
		status, body, err := t.chat(ctx, url, c, 32)
		if err == nil && status == http.StatusOK {
			continue
		}
		if noMemoryRE.MatchString(body) {
			return false, nil
		}
		select {
		case <-oom:
			return false, nil
		case <-time.After(oomLineWait):
		case <-ctx.Done():
		}
		if err != nil {
			return false, err
		}
		return false, fmt.Errorf("HTTP %d %s", status, strings.TrimSpace(body))
	}
	return true, nil
}

// testImage is a two-colour PNG with sides of px, as a data URL.
func testImage(px int) string {
	img := image.NewPaletted(image.Rect(0, 0, px, px), color.Palette{color.RGBA{R: 200, A: 255}, color.RGBA{B: 200, A: 255}})
	for i := range img.Pix {
		img.Pix[i] = uint8((i%px/64 + i/px/64) % 2)
	}
	var b bytes.Buffer
	png.Encode(&b, img)
	return "data:image/png;base64," + base64.StdEncoding.EncodeToString(b.Bytes())
}

func (t *Tuner) authorize(req *http.Request) {
	if t.plan.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+t.plan.APIKey)
	}
}

// chat sends one user message and returns the status and the start of the answer.
func (t *Tuner) chat(ctx context.Context, url string, content any, maxTokens int) (int, string, error) {
	body := map[string]any{"max_tokens": maxTokens, "messages": []any{map[string]any{"role": "user", "content": content}}}
	if model, _ := t.plan.Probe["model-id"].(string); model != "" {
		body["model"] = model
	}
	b, _ := json.Marshal(body)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url+"/v1/chat/completions", bytes.NewReader(b))
	if err != nil {
		return 0, "", err
	}
	req.Header.Set("Content-Type", "application/json")
	t.authorize(req)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return 0, "", err
	}
	defer resp.Body.Close()
	head, _ := io.ReadAll(io.LimitReader(resp.Body, 2000))
	_, err = io.Copy(io.Discard, resp.Body)
	return resp.StatusCode, string(head), err
}

// ctxTrain reads meta.n_ctx_train from /v1/models (0 when unknown).
func (t *Tuner) ctxTrain(ctx context.Context, base string) int {
	ctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, base+"/v1/models", nil)
	if err != nil {
		return 0
	}
	t.authorize(req)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return 0
	}
	defer resp.Body.Close()
	var m struct {
		Data []struct {
			Meta map[string]any `json:"meta"`
		} `json:"data"`
	}
	if json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(&m) != nil || len(m.Data) == 0 {
		return 0
	}
	n, _ := m.Data[0].Meta["n_ctx_train"].(float64)
	return int(n)
}

// bench starts the server at ctxTokens and sends the fixed prompt Bench.Requests times; decode
// tok/s comes from the server's request stats line. A bench failure is reported in the result,
// not as an error (the context search is still valid); only cancel is an error.
func (t *Tuner) bench(ctx context.Context, ctxTokens int) (*BenchResult, error) {
	n := t.opts.Bench.Requests
	t.emit(Event{Type: EvBenchStart, Context: ctxTokens, N: n})
	done := make(chan *logparse.Request, 16)
	sup := t.newSupervisor(func(e supervisor.Event) {
		if e.Type == supervisor.EvServer && e.Server != nil && e.Server.Kind == logparse.KindRequestDone {
			select {
			case done <- e.Server.Request:
			default:
			}
		}
	})
	defer sup.Stop()
	out := &BenchResult{Context: ctxTokens, DecodeTokS: []float64{}}
	failed := func(err error) (*BenchResult, error) {
		if ctx.Err() != nil {
			return nil, cancelled()
		}
		out.Error = err.Error()
		t.emit(Event{Type: EvBenchFailed, Message: out.Error})
		return out, nil
	}
	res, err := sup.Start(t.request(ctx, ctxTokens))
	if err != nil {
		return failed(err)
	}
	out.FreeMiB = t.freeMiB(ctx, sup)
	for i := 1; i <= n; i++ {
		if ctx.Err() != nil {
			return nil, cancelled()
		}
		status, _, err := t.chat(ctx, res.URL, BenchPrompt, t.opts.Bench.MaxTokens)
		if err != nil {
			return failed(fmt.Errorf("bench request: %w", err))
		}
		if status != http.StatusOK {
			return failed(fmt.Errorf("bench request failed with HTTP %d", status))
		}
		select {
		case r := <-done:
			if r.DecodeTokS > 0 {
				out.DecodeTokS = append(out.DecodeTokS, r.DecodeTokS)
			}
			t.emit(Event{Type: EvBench, N: i, DecodeTokS: r.DecodeTokS})
		case <-time.After(benchWait):
			return failed(errors.New("no stats line for the bench request"))
		case <-ctx.Done():
			return nil, cancelled()
		}
	}
	out.FreeMiB = t.freeMiB(ctx, sup) // after the first prompts, where the server's buffers have grown
	return out, nil
}

// VisionResidency is the vision residency options run with: "" when vision is off, else
// vision-residency or ninfer's default "cpu" (SPEC §5.5).
func VisionResidency(o map[string]any) string {
	if v, ok := o["vision"]; !ok || fmt.Sprint(v) != "true" {
		return ""
	}
	if r, ok := o["vision-residency"]; ok && fmt.Sprint(r) != "" {
		return fmt.Sprint(r)
	}
	return "cpu"
}

// ProfileFromResult builds a tuner profile from base (the tuned profile) and its result.
func ProfileFromResult(base config.Profile, r *Result, id, name string) config.Profile {
	p := base
	p.ID, p.Name, p.Source = id, name, config.SourceTuner
	if p.Name == "" {
		p.Name = id
	}
	p.Options = map[string]any{}
	for k, v := range base.Options {
		p.Options[k] = v
	}
	for k, v := range r.Save {
		if v == nil {
			delete(p.Options, k)
		} else {
			p.Options[k] = v
		}
	}
	p.Options[engine.ForProfile(&base).ContextKey()] = r.RecommendedContext
	if base.StrictTools.Only != nil {
		p.StrictTools.Only = append([]string{}, base.StrictTools.Only...)
	}
	m := &config.Measured{MaxContext: r.MaxContext, RecommendedContext: r.RecommendedContext,
		Probes: len(r.Probes), Vision: VisionResidency(base.Options)}
	if r.GPU != nil {
		m.GPU, m.VRAMTotalMiB, m.VRAMUsedBeforeMiB = r.GPU.Name, r.GPU.TotalMiB, r.GPU.UsedBeforeMiB
	}
	if r.FreeAfterStartMiB != nil {
		m.FreeAfterStartMiB = int(math.Round(*r.FreeAfterStartMiB))
	}
	if r.DecodeTokS != nil {
		m.DecodeTokS = *r.DecodeTokS
	}
	at := time.Now()
	if r.FinishedAt != nil {
		at = *r.FinishedAt
	}
	m.At = at.UTC().Format(time.RFC3339)
	p.Measured = m
	return p
}
