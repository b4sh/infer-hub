package app

import (
	"context"
	"sync"
	"time"

	"infer-hub/internal/gpu"
	"infer-hub/internal/logparse"
	"infer-hub/internal/supervisor"
	"infer-hub/internal/sysmem"
)

// Metric history kept per run (reset at each start), for the UI's tile charts.
const (
	MaxRequestSamples = 2000 // the UI charts show the last 5 min, the means cover all
	MaxVRAMSamples    = 300
	MaxMemSamples     = 300
	// DefaultVRAMInterval is how often VRAM is sampled while a server is starting or ready.
	DefaultVRAMInterval = 2 * time.Second
	EvMetric            = "metric" // Data MetricEvent
)

// RequestSample is one finished request.
type RequestSample struct {
	At           time.Time `json:"at"`
	Req          int       `json:"req"`
	DecodeTokS   float64   `json:"decodeTokS,omitempty"`
	OutputTokens int       `json:"outputTokens,omitempty"`
	SpecDrafted  int       `json:"specDrafted,omitempty"`
	SpecAccepted int       `json:"specAccepted,omitempty"`
	// Prefill (Stage 26); 0 when the done line has no such field.
	PrefillTokS  float64 `json:"prefillTokS,omitempty"`
	PromptTokens int     `json:"promptTokens,omitempty"`
	CachedTokens int     `json:"cachedTokens,omitempty"`
	TTFTms       float64 `json:"ttftMs,omitempty"`
	PrefillMs    float64 `json:"prefillMs,omitempty"` // Basalt only
	TotalMs      float64 `json:"totalMs,omitempty"`   // request time when the log has it (Stage 38)
	// Basalt (§3.4): draft acceptance and expert cache hit (%).
	AcceptPct    *float64 `json:"acceptPct,omitempty"`
	ExpertHitPct *float64 `json:"expertHitPct,omitempty"`
}

// VRAMSample is one nvidia-smi reading of the run's GPU; PowerW / PowerLimitW (Stage 38) are nil
// when the GPU reports no power.
type VRAMSample struct {
	At          time.Time `json:"at"`
	UsedMiB     int       `json:"usedMiB"`
	TotalMiB    int       `json:"totalMiB"`
	PowerW      *float64  `json:"powerW,omitempty"`
	PowerLimitW *float64  `json:"powerLimitW,omitempty"`
}

// MemSample is one host RAM reading; ServerMiB is the working set of the server process
// and its descendants (nil when there is no server process or it could not be read).
type MemSample struct {
	At        time.Time `json:"at"`
	UsedMiB   int64     `json:"usedMiB"`
	TotalMiB  int64     `json:"totalMiB"`
	ServerMiB *int64    `json:"serverMiB,omitempty"`
}

// Metrics is the history of the current (or last) run.
type Metrics struct {
	Requests []RequestSample `json:"requests"`
	VRAM     []VRAMSample    `json:"vram"`
	Mem      []MemSample     `json:"mem"`
}

// MetricEvent is the payload of an EvMetric event; exactly one field is set.
type MetricEvent struct {
	Request *RequestSample `json:"request,omitempty"`
	VRAM    *VRAMSample    `json:"vram,omitempty"`
	Mem     *MemSample     `json:"mem,omitempty"`
}

// pushCapped appends v and drops the oldest entries beyond max.
func pushCapped[T any](s []T, v T, max int) []T {
	s = append(s, v)
	if len(s) > max {
		s = append(s[:0:0], s[len(s)-max:]...)
	}
	return s
}

type metrics struct {
	mu       sync.Mutex
	requests []RequestSample
	vram     []VRAMSample
	mem      []MemSample
	energy   energyMeter        // GPU energy of the run (Stage 38)
	gen      int                // bumped at each reset; a poller only adds samples of its own gen
	stop     context.CancelFunc // stops the running VRAM poller, nil when none
	wg       sync.WaitGroup
}

func (m *metrics) snapshot() Metrics {
	m.mu.Lock()
	defer m.mu.Unlock()
	return Metrics{Requests: append([]RequestSample{}, m.requests...), VRAM: append([]VRAMSample{}, m.vram...),
		Mem: append([]MemSample{}, m.mem...)}
}

// Metrics returns the request, VRAM and memory history of the current (or last) run.
func (a *App) Metrics() Metrics { return a.metrics.snapshot() }

// onMetricsServerEvent updates the history from a supervisor event (called synchronously).
func (a *App) onMetricsServerEvent(e supervisor.Event) {
	switch {
	case e.Type == supervisor.EvState && e.State == supervisor.Starting:
		a.startVRAMPoller()
	case e.Type == supervisor.EvState && (e.State == supervisor.Stopped || e.State == supervisor.Failed):
		a.stopVRAMPoller()
	case e.Type == supervisor.EvServer && e.Server != nil && e.Server.Kind == logparse.KindRequestDone && e.Server.Request != nil:
		r := e.Server.Request
		s := RequestSample{At: e.At, Req: r.Req, DecodeTokS: r.DecodeTokS, OutputTokens: r.OutputTokens,
			SpecDrafted: r.SpecDrafted, SpecAccepted: r.SpecAccepted, AcceptPct: r.AcceptPct, ExpertHitPct: r.ExpertHitPct,
			PrefillTokS: r.PrefillTokS, PromptTokens: r.PromptTokens, CachedTokens: r.CachedTokens,
			TTFTms: r.TTFTms, PrefillMs: r.PrefillMs, TotalMs: r.TotalMs}
		if s.At.IsZero() {
			s.At = time.Now()
		}
		m := &a.metrics
		m.mu.Lock()
		m.requests = pushCapped(m.requests, s, MaxRequestSamples)
		m.energy.addRequest(s.At, requestDuration(s))
		m.mu.Unlock()
		a.emit(SrcApp, EvMetric, MetricEvent{Request: &s})
	}
}

// startVRAMPoller resets the history and starts sampling VRAM and host memory (once per start; a Starting
// event while a poller runs, e.g. a step-down retry, keeps it).
func (a *App) startVRAMPoller() {
	m := &a.metrics
	m.mu.Lock()
	if m.stop != nil {
		m.mu.Unlock()
		return
	}
	m.gen++
	gen := m.gen
	m.requests, m.vram, m.mem = nil, nil, nil
	m.energy = energyMeter{}
	ctx, cancel := context.WithCancel(context.Background())
	m.stop = cancel
	m.wg.Add(1)
	m.mu.Unlock()

	interval := a.opt.VRAMInterval
	if interval <= 0 {
		interval = DefaultVRAMInterval
	}
	go func() {
		defer m.wg.Done()
		dev := a.runDevice()
		t := time.NewTicker(interval)
		defer t.Stop()
		for {
			a.sampleVRAM(ctx, gen, dev)
			a.sampleMem(ctx, gen)
			select {
			case <-ctx.Done():
				return
			case <-t.C:
			}
		}
	}()
}

// runDevice is the GPU the running profile selects (its `device` option, as in the tuner).
func (a *App) runDevice() int {
	r := a.sup.Status().Run
	if r == nil {
		return 0
	}
	p, err := a.store.Profile(r.ProfileID)
	if err != nil {
		return 0
	}
	return gpu.Device(p.Options)
}

func (a *App) sampleVRAM(ctx context.Context, gen, dev int) {
	gs, err := a.gpus(ctx)
	g := gpu.Find(gs, dev)
	if err != nil || g == nil {
		return // nvidia-smi missing or failed, or no such GPU: no sample
	}
	s := VRAMSample{At: time.Now(), UsedMiB: g.UsedMiB, TotalMiB: g.TotalMiB, PowerW: g.PowerW, PowerLimitW: g.PowerLimitW}
	m := &a.metrics
	m.mu.Lock()
	if ctx.Err() != nil || gen != m.gen {
		m.mu.Unlock()
		return
	}
	m.vram = pushCapped(m.vram, s, MaxVRAMSamples)
	totalWh, reqWh := m.energy.addSample(s.At, s.PowerW)
	m.mu.Unlock()
	a.emit(SrcApp, EvMetric, MetricEvent{VRAM: &s})
	if s.PowerW != nil {
		a.addEnergy(totalWh, reqWh, false)
	}
}

func (a *App) hostMem() (sysmem.HostMem, error) {
	if a.opt.HostMem != nil {
		return a.opt.HostMem()
	}
	return sysmem.Host()
}

func (a *App) treeMem(pid int) (int64, error) {
	if a.opt.TreeMem != nil {
		return a.opt.TreeMem(pid)
	}
	return sysmem.TreeWorkingSet(pid)
}

// sampleMem adds one host memory sample; a failed host read skips it, a failed tree read
// (or no server process) only leaves ServerMiB out.
func (a *App) sampleMem(ctx context.Context, gen int) {
	h, err := a.hostMem()
	if err != nil {
		return
	}
	s := MemSample{At: time.Now(), UsedMiB: h.UsedMiB(), TotalMiB: h.TotalMiB}
	if pid := a.sup.Status().PID; pid > 0 {
		if n, err := a.treeMem(pid); err == nil {
			s.ServerMiB = &n
		}
	}
	m := &a.metrics
	m.mu.Lock()
	if ctx.Err() != nil || gen != m.gen {
		m.mu.Unlock()
		return
	}
	m.mem = pushCapped(m.mem, s, MaxMemSamples)
	m.mu.Unlock()
	a.emit(SrcApp, EvMetric, MetricEvent{Mem: &s})
}

// stopVRAMPoller stops sampling; the history stays until the next start.
// stopVRAMPoller stops the poller and, synchronously (a new start right after must not skip
// it), counts the requests still waiting for a sample and writes the run's energy.
func (a *App) stopVRAMPoller() {
	m := &a.metrics
	m.mu.Lock()
	stop := m.stop
	m.stop = nil
	if stop == nil {
		m.mu.Unlock()
		return
	}
	stop() // under m.mu: sampleVRAM checks ctx.Err() under it, so no sample comes after the flush
	hadPower := len(m.energy.curve) > 0
	reqWh := m.energy.flush()
	m.mu.Unlock()
	if hadPower {
		a.addEnergy(0, reqWh, true)
	}
}
