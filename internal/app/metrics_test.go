package app

import (
	"context"
	"errors"
	"sync/atomic"
	"testing"
	"time"

	"infer-hub/internal/gpu"
	"infer-hub/internal/logparse"
	"infer-hub/internal/supervisor"
)

func TestPushCapped(t *testing.T) {
	var s []int
	for i := 1; i <= 7; i++ {
		s = pushCapped(s, i, 3)
	}
	if len(s) != 3 || s[0] != 5 || s[2] != 7 {
		t.Fatalf("%v", s)
	}
}

// countingGPUs returns a GPU reader whose used MiB grows by 1 per call; calls fail while fail > 0.
func countingGPUs(calls *atomic.Int32, fail int32) func(context.Context) ([]gpu.GPU, error) {
	return func(context.Context) ([]gpu.GPU, error) {
		n := calls.Add(1)
		if n <= fail {
			return nil, errors.New("nvidia-smi: not found")
		}
		return []gpu.GPU{{Name: "Fake GPU", TotalMiB: 16000, UsedMiB: 1000 + int(n)}}, nil
	}
}

func TestMetricsDuringRun(t *testing.T) {
	e := newEnv(t, true, "FAKE_REQUESTS=5")
	var calls atomic.Int32
	e.app.opt.GPUs = countingGPUs(&calls, 2) // the first two readings fail and are skipped
	e.app.opt.VRAMInterval = 10 * time.Millisecond

	if err := e.app.StartServer("m-default"); err != nil {
		t.Fatal(err)
	}
	e.waitState(t, supervisor.Ready)
	waitFor(t, "5 request samples and 3 VRAM samples", func() bool {
		m := e.app.Metrics()
		return len(m.Requests) == 5 && len(m.VRAM) >= 3
	})
	m := e.app.Metrics()
	for i, r := range m.Requests {
		if r.Req != i+1 || r.DecodeTokS != float64(110+i*10) || r.SpecDrafted != 100 || r.SpecAccepted != 50 || r.At.IsZero() {
			t.Fatalf("request %d: %+v", i, r)
		}
	}
	if v := m.VRAM[0]; v.TotalMiB != 16000 || v.UsedMiB != 1003 { // call 3 is the first that works
		t.Fatalf("%+v", v)
	}
	var reqEv, vramEv int
	for _, ev := range e.events.find(SrcApp, EvMetric) {
		me := ev.Data.(MetricEvent)
		if me.Request != nil {
			reqEv++
		}
		if me.VRAM != nil {
			vramEv++
		}
	}
	if reqEv != 5 || vramEv < 3 {
		t.Fatalf("metric events: %d requests, %d vram", reqEv, vramEv)
	}

	// stopping stops the poller; the history stays
	e.app.StopServer()
	e.waitState(t, supervisor.Stopped)
	n := len(e.app.Metrics().VRAM)
	c := calls.Load()
	time.Sleep(100 * time.Millisecond)
	if got := e.app.Metrics(); len(got.VRAM) != n || len(got.Requests) != 5 || calls.Load() != c {
		t.Fatalf("poller still running: vram %d -> %d, calls %d -> %d", n, len(got.VRAM), c, calls.Load())
	}

	// a new start resets the history
	before := time.Now()
	if err := e.app.StartServer("m-default"); err != nil {
		t.Fatal(err)
	}
	e.waitState(t, supervisor.Ready)
	waitFor(t, "requests of the second run", func() bool { return len(e.app.Metrics().Requests) == 5 })
	for _, v := range e.app.Metrics().VRAM {
		if v.At.Before(before) {
			t.Fatalf("old VRAM sample kept: %+v", v)
		}
	}
}

func TestMetricsNoGPU(t *testing.T) {
	e := newEnv(t, true)
	var calls atomic.Int32
	e.app.opt.GPUs = countingGPUs(&calls, 1<<30) // always fails
	e.app.opt.VRAMInterval = 10 * time.Millisecond
	if err := e.app.StartServer("m-default"); err != nil {
		t.Fatal(err)
	}
	e.waitState(t, supervisor.Ready)
	waitFor(t, "a few VRAM readings", func() bool { return calls.Load() >= 3 })
	if m := e.app.Metrics(); len(m.VRAM) != 0 {
		t.Fatalf("%+v", m.VRAM)
	}
	if e.app.sup.State() != supervisor.Ready {
		t.Fatal("server affected by nvidia-smi errors")
	}
}

func TestMetricsRequestLimit(t *testing.T) {
	e := newEnv(t, false)
	for i := 1; i <= MaxRequestSamples+50; i++ {
		e.app.onMetricsServerEvent(supervisor.Event{Type: supervisor.EvServer, At: time.Now(),
			Server: &logparse.Event{Kind: logparse.KindRequestDone, Request: &logparse.Request{Req: i, DecodeTokS: 100}}})
	}
	m := e.app.Metrics()
	if len(m.Requests) != MaxRequestSamples || m.Requests[0].Req != 51 || m.Requests[MaxRequestSamples-1].Req != MaxRequestSamples+50 {
		t.Fatalf("len %d, first %d", len(m.Requests), m.Requests[0].Req)
	}
}

func TestMetricsVRAMLimit(t *testing.T) {
	e := newEnv(t, false)
	var calls atomic.Int32
	e.app.opt.GPUs = countingGPUs(&calls, 0)
	e.app.metrics.gen = 1
	for i := 0; i < MaxVRAMSamples+20; i++ {
		e.app.sampleVRAM(context.Background(), 1)
	}
	m := e.app.Metrics()
	if len(m.VRAM) != MaxVRAMSamples || m.VRAM[len(m.VRAM)-1].UsedMiB != 1000+MaxVRAMSamples+20 {
		t.Fatalf("len %d, last %+v", len(m.VRAM), m.VRAM[len(m.VRAM)-1])
	}
	e.app.sampleVRAM(context.Background(), 0) // a sample of an old run is dropped
	if len(e.app.Metrics().VRAM) != MaxVRAMSamples || e.app.Metrics().VRAM[MaxVRAMSamples-1].UsedMiB != 1000+MaxVRAMSamples+20 {
		t.Fatal("stale-generation sample added")
	}
}
