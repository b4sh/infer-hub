package app

import (
	"context"
	"sync"
	"time"

	"infer-hub/internal/logparse"
	"infer-hub/internal/supervisor"
)

// Metric history kept per run (reset at each start), for the UI's tile charts.
const (
	MaxRequestSamples = 200
	MaxVRAMSamples    = 300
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
	// Basalt (§3.4): draft acceptance and expert cache hit (%).
	AcceptPct    *float64 `json:"acceptPct,omitempty"`
	ExpertHitPct *float64 `json:"expertHitPct,omitempty"`
}

// VRAMSample is one nvidia-smi reading of the first GPU.
type VRAMSample struct {
	At       time.Time `json:"at"`
	UsedMiB  int       `json:"usedMiB"`
	TotalMiB int       `json:"totalMiB"`
}

// Metrics is the history of the current (or last) run.
type Metrics struct {
	Requests []RequestSample `json:"requests"`
	VRAM     []VRAMSample    `json:"vram"`
}

// MetricEvent is the payload of an EvMetric event; exactly one field is set.
type MetricEvent struct {
	Request *RequestSample `json:"request,omitempty"`
	VRAM    *VRAMSample    `json:"vram,omitempty"`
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
	gen      int                // bumped at each reset; a poller only adds samples of its own gen
	stop     context.CancelFunc // stops the running VRAM poller, nil when none
	wg       sync.WaitGroup
}

func (m *metrics) snapshot() Metrics {
	m.mu.Lock()
	defer m.mu.Unlock()
	return Metrics{Requests: append([]RequestSample{}, m.requests...), VRAM: append([]VRAMSample{}, m.vram...)}
}

// Metrics returns the request and VRAM history of the current (or last) run.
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
			SpecDrafted: r.SpecDrafted, SpecAccepted: r.SpecAccepted, AcceptPct: r.AcceptPct, ExpertHitPct: r.ExpertHitPct}
		if s.At.IsZero() {
			s.At = time.Now()
		}
		m := &a.metrics
		m.mu.Lock()
		m.requests = pushCapped(m.requests, s, MaxRequestSamples)
		m.mu.Unlock()
		a.emit(SrcApp, EvMetric, MetricEvent{Request: &s})
	}
}

// startVRAMPoller resets the history and starts sampling VRAM (once per start; a Starting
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
	m.requests, m.vram = nil, nil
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
		t := time.NewTicker(interval)
		defer t.Stop()
		for {
			a.sampleVRAM(ctx, gen)
			select {
			case <-ctx.Done():
				return
			case <-t.C:
			}
		}
	}()
}

func (a *App) sampleVRAM(ctx context.Context, gen int) {
	gs, err := a.gpus(ctx)
	if err != nil || len(gs) == 0 {
		return // nvidia-smi missing or failed: no sample
	}
	s := VRAMSample{At: time.Now(), UsedMiB: gs[0].UsedMiB, TotalMiB: gs[0].TotalMiB}
	m := &a.metrics
	m.mu.Lock()
	if ctx.Err() != nil || gen != m.gen {
		m.mu.Unlock()
		return
	}
	m.vram = pushCapped(m.vram, s, MaxVRAMSamples)
	m.mu.Unlock()
	a.emit(SrcApp, EvMetric, MetricEvent{VRAM: &s})
}

// stopVRAMPoller stops sampling; the history stays until the next start.
func (a *App) stopVRAMPoller() {
	m := &a.metrics
	m.mu.Lock()
	stop := m.stop
	m.stop = nil
	m.mu.Unlock()
	if stop != nil {
		stop()
	}
}
