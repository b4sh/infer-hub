package app

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"infer-hub/internal/gpu"
	"infer-hub/internal/logparse"
	"infer-hub/internal/supervisor"
	"infer-hub/internal/sysmem"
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

func fp(v float64) *float64 { return &v }

// Stage 38.2: the GPU's board power goes into the VRAM samples; a GPU without power leaves the
// fields out of the JSON.
func TestMetricsPower(t *testing.T) {
	for _, withPower := range []bool{true, false} {
		e := newEnv(t, true, "FAKE_REQUESTS=1")
		e.app.opt.GPUs = func(context.Context) ([]gpu.GPU, error) {
			g := gpu.GPU{Name: "Fake GPU", TotalMiB: 16000, UsedMiB: 1000}
			if withPower {
				g.PowerW, g.PowerLimitW = fp(120.5), fp(300)
			}
			return []gpu.GPU{g}, nil
		}
		e.app.opt.VRAMInterval = 10 * time.Millisecond
		if err := e.app.StartServer("m-default"); err != nil {
			t.Fatal(err)
		}
		e.waitState(t, supervisor.Ready)
		waitFor(t, "a VRAM sample", func() bool { return len(e.app.Metrics().VRAM) > 0 })
		b, _ := json.Marshal(e.app.Metrics().VRAM[0])
		has := strings.Contains(string(b), `"powerW":120.5,"powerLimitW":300`)
		if has != withPower || (!withPower && strings.Contains(string(b), "power")) {
			t.Fatalf("withPower=%v: %s", withPower, b)
		}
		e.app.StopServer()
		e.waitState(t, supervisor.Stopped)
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

// Stage 26.1: request samples carry the prefill fields of the done line, in the history and in
// the metric events.
func TestMetricsPrefillNinfer(t *testing.T) {
	e := newEnv(t, true, "FAKE_REQUESTS=1")
	checkPrefillSamples(t, e, "m-default", []string{
		`"prefillTokS":1160,"promptTokens":204,"ttftMs":15`,
	})
}

// The second request is served from the cache: Basalt prints no prefill rate.
func TestMetricsPrefillBasalt(t *testing.T) {
	e := basaltEnv(t, "FAKE_REQUESTS=2", "FAKE_COLD=1")
	checkPrefillSamples(t, e, "b-default", []string{
		`"prefillTokS":2615,"promptTokens":2036,"ttftMs":400,"prefillMs":800`,
		`"promptTokens":2036,"cachedTokens":2032`,
	})
}

// checkPrefillSamples runs the profile and compares the prefill fields of each sample's JSON
// (want: fields in struct order; a field not listed must be omitted).
func checkPrefillSamples(t *testing.T, e *env, profile string, want []string) {
	t.Helper()
	if err := e.app.StartServer(profile); err != nil {
		t.Fatal(err)
	}
	defer e.app.StopServer()
	e.waitState(t, supervisor.Ready)
	events := func() []RequestSample {
		var out []RequestSample
		for _, ev := range e.events.find(SrcApp, EvMetric) {
			if r := ev.Data.(MetricEvent).Request; r != nil {
				out = append(out, *r)
			}
		}
		return out
	}
	waitFor(t, "request samples", func() bool {
		return len(e.app.Metrics().Requests) == len(want) && len(events()) == len(want)
	})
	for name, samples := range map[string][]RequestSample{"history": e.app.Metrics().Requests, "events": events()} {
		for i, s := range samples {
			b, err := json.Marshal(s)
			if err != nil {
				t.Fatal(err)
			}
			var m map[string]json.RawMessage
			if err := json.Unmarshal(b, &m); err != nil {
				t.Fatal(err)
			}
			var got []string
			for _, k := range []string{"prefillTokS", "promptTokens", "cachedTokens", "ttftMs", "prefillMs"} {
				if v, ok := m[k]; ok {
					got = append(got, `"`+k+`":`+string(v))
				}
			}
			if g := strings.Join(got, ","); g != want[i] {
				t.Errorf("%s, request %d: got %s, want %s", name, i+1, g, want[i])
			}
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
		e.app.sampleVRAM(context.Background(), 1, 0)
	}
	m := e.app.Metrics()
	if len(m.VRAM) != MaxVRAMSamples || m.VRAM[len(m.VRAM)-1].UsedMiB != 1000+MaxVRAMSamples+20 {
		t.Fatalf("len %d, last %+v", len(m.VRAM), m.VRAM[len(m.VRAM)-1])
	}
	e.app.sampleVRAM(context.Background(), 0, 0) // a sample of an old run is dropped
	if len(e.app.Metrics().VRAM) != MaxVRAMSamples || e.app.Metrics().VRAM[MaxVRAMSamples-1].UsedMiB != 1000+MaxVRAMSamples+20 {
		t.Fatal("stale-generation sample added")
	}
}

// The VRAM tile reads the GPU the profile's device option selects, as the tuner does; an index
// nvidia-smi does not list gives no sample.
func TestMetricsVRAMDevice(t *testing.T) {
	e := newEnv(t, true)
	e.app.opt.GPUs = func(context.Context) ([]gpu.GPU, error) {
		return []gpu.GPU{{Index: 0, TotalMiB: 8000, UsedMiB: 100}, {Index: 1, TotalMiB: 24000, UsedMiB: 200}}, nil
	}
	e.app.metrics.gen = 1
	e.app.sampleVRAM(context.Background(), 1, 1)
	if v := e.app.Metrics().VRAM; len(v) != 1 || v[0].TotalMiB != 24000 || v[0].UsedMiB != 200 {
		t.Fatalf("%+v", v)
	}
	e.app.sampleVRAM(context.Background(), 1, 2)
	if len(e.app.Metrics().VRAM) != 1 {
		t.Fatal("sample from a missing GPU")
	}
	if d := e.app.runDevice(); d != 0 {
		t.Fatalf("no run: device %d", d)
	}
	p, _ := e.app.store.Profile("m-default")
	p.Options["device"] = json.Number("1")
	if err := e.app.store.PutProfile(p); err != nil {
		t.Fatal(err)
	}
	if err := e.app.StartServer("m-default"); err != nil {
		t.Fatal(err)
	}
	e.waitState(t, supervisor.Ready)
	if d := e.app.runDevice(); d != 1 {
		t.Fatalf("running device %d", d)
	}
	// Stage 39.8: an edit of the profile's device does not move the run's GPU
	p.Options["device"] = json.Number("0")
	if err := e.app.store.PutProfile(p); err != nil {
		t.Fatal(err)
	}
	if d := e.app.runDevice(); d != 1 {
		t.Fatalf("device after the profile edit %d, want the run's 1", d)
	}
	e.app.StopServer()
	if d := e.app.runDevice(); d != 1 {
		t.Fatalf("last run's device %d", d)
	}
}

// Stage 39.8: with two GPUs the samples stay on the GPU the run started on when the profile's
// device is edited, including an edit made before the poller reads the device.
func TestMetricsVRAMRunGPU(t *testing.T) {
	e := newEnv(t, true)
	e.app.opt.GPUs = func(context.Context) ([]gpu.GPU, error) {
		return []gpu.GPU{{Index: 0, TotalMiB: 8000, UsedMiB: 100}, {Index: 1, TotalMiB: 24000, UsedMiB: 200}}, nil
	}
	e.app.opt.VRAMInterval = 10 * time.Millisecond
	p, _ := e.app.store.Profile("m-default")
	p.Options["device"] = json.Number("1")
	if err := e.app.store.PutProfile(p); err != nil {
		t.Fatal(err)
	}
	if err := e.app.StartServer("m-default"); err != nil {
		t.Fatal(err)
	}
	p.Options["device"] = json.Number("0") // right after the start
	if err := e.app.store.PutProfile(p); err != nil {
		t.Fatal(err)
	}
	e.waitState(t, supervisor.Ready)
	waitFor(t, "three VRAM samples", func() bool { return len(e.app.Metrics().VRAM) >= 3 })
	for _, v := range e.app.Metrics().VRAM {
		if v.TotalMiB != 24000 {
			t.Fatalf("sample of GPU 0: %+v", v)
		}
	}
	e.app.StopServer()
}

// fakeHostMem returns a host reader whose used MiB grows by 1 per call; calls fail while fail > 0.
func fakeHostMem(calls *atomic.Int32, fail int32) func() (sysmem.HostMem, error) {
	return func() (sysmem.HostMem, error) {
		n := calls.Add(1)
		if n <= fail {
			return sysmem.HostMem{}, errors.New("host read failed")
		}
		return sysmem.HostMem{TotalMiB: 65536, AvailMiB: 65536 - 8000 - int64(n)}, nil
	}
}

func TestMemSamplesDuringRun(t *testing.T) {
	e := newEnv(t, true)
	var gpuCalls, hostCalls atomic.Int32
	var treePID atomic.Int64
	e.app.opt.GPUs = countingGPUs(&gpuCalls, 1<<30) // nvidia-smi always fails: memory samples still taken
	e.app.opt.HostMem = fakeHostMem(&hostCalls, 2)  // the first two host reads fail and are skipped
	e.app.opt.TreeMem = func(pid int) (int64, error) { treePID.Store(int64(pid)); return 1234, nil }
	e.app.opt.VRAMInterval = 10 * time.Millisecond

	if err := e.app.StartServer("m-default"); err != nil {
		t.Fatal(err)
	}
	e.waitState(t, supervisor.Ready)
	pid := e.app.sup.Status().PID
	waitFor(t, "memory samples with the server value", func() bool {
		m := e.app.Metrics().Mem
		return len(m) >= 3 && m[len(m)-1].ServerMiB != nil
	})
	m := e.app.Metrics()
	if len(m.VRAM) != 0 {
		t.Fatalf("vram %+v", m.VRAM)
	}
	if s := m.Mem[0]; s.TotalMiB != 65536 || s.UsedMiB != 8003 || s.At.IsZero() { // call 3 is the first that works
		t.Fatalf("%+v", s)
	}
	if s := m.Mem[len(m.Mem)-1]; *s.ServerMiB != 1234 || treePID.Load() != int64(pid) || pid == 0 {
		t.Fatalf("%+v, tree pid %d, server pid %d", s, treePID.Load(), pid)
	}
	var memEv int
	for _, ev := range e.events.find(SrcApp, EvMetric) {
		if me := ev.Data.(MetricEvent); me.Mem != nil {
			memEv++
			if me.VRAM != nil || me.Request != nil {
				t.Fatalf("more than one field set: %+v", me)
			}
		}
	}
	if memEv < 3 {
		t.Fatalf("%d mem events", memEv)
	}

	// a new start resets the memory history
	e.app.StopServer()
	e.waitState(t, supervisor.Stopped)
	if len(e.app.Metrics().Mem) == 0 {
		t.Fatal("history dropped at stop")
	}
	before := time.Now()
	if err := e.app.StartServer("m-default"); err != nil {
		t.Fatal(err)
	}
	e.waitState(t, supervisor.Ready)
	waitFor(t, "memory samples of the second run", func() bool { return len(e.app.Metrics().Mem) >= 1 })
	for _, s := range e.app.Metrics().Mem {
		if s.At.Before(before) {
			t.Fatalf("old memory sample kept: %+v", s)
		}
	}
}

func TestMemSampleNoServer(t *testing.T) {
	e := newEnv(t, false)
	var hostCalls atomic.Int32
	e.app.opt.HostMem = fakeHostMem(&hostCalls, 0)
	e.app.opt.TreeMem = func(int) (int64, error) { t.Fatal("tree read without a server process"); return 0, nil }
	e.app.metrics.gen = 1
	e.app.sampleMem(context.Background(), 1) // no server process: no ServerMiB, tree not read
	if m := e.app.Metrics().Mem; len(m) != 1 || m[0].ServerMiB != nil || m[0].UsedMiB != 8001 {
		t.Fatalf("%+v", m)
	}
}

func TestMetricsMemLimit(t *testing.T) {
	e := newEnv(t, false)
	var calls atomic.Int32
	e.app.opt.HostMem = fakeHostMem(&calls, 0)
	e.app.metrics.gen = 1
	for i := 0; i < MaxMemSamples+20; i++ {
		e.app.sampleMem(context.Background(), 1)
	}
	m := e.app.Metrics().Mem
	if len(m) != MaxMemSamples || m[len(m)-1].UsedMiB != 8000+MaxMemSamples+20 || m[0].ServerMiB != nil {
		t.Fatalf("len %d, last %+v", len(m), m[len(m)-1])
	}
	e.app.sampleMem(context.Background(), 0) // a sample of an old run is dropped
	if m := e.app.Metrics().Mem; len(m) != MaxMemSamples || m[MaxMemSamples-1].UsedMiB != 8000+MaxMemSamples+20 {
		t.Fatal("stale-generation sample added")
	}
}

func TestStatusHostMem(t *testing.T) {
	e := newEnv(t, false)
	fail := false
	e.app.opt.HostMem = func() (sysmem.HostMem, error) {
		if fail {
			return sysmem.HostMem{}, errors.New("host read failed")
		}
		return sysmem.HostMem{TotalMiB: 65536, AvailMiB: 40000}, nil
	}
	st := e.app.Status(context.Background(), true)
	if st.Host == nil || st.Host.TotalMiB != 65536 || st.Host.AvailMiB != 40000 {
		t.Fatalf("host %+v", st.Host)
	}
	b, _ := json.Marshal(st)
	if !strings.Contains(string(b), `"host":{"totalMiB":65536,"availMiB":40000}`) {
		t.Fatalf("json %s", b)
	}
	if st := e.app.Status(context.Background(), false); st.Host != nil {
		t.Fatal("host read for the short status")
	}
	fail = true
	st = e.app.Status(context.Background(), true)
	b, _ = json.Marshal(st)
	if st.Host != nil || strings.Contains(string(b), `"host"`) {
		t.Fatalf("failed read gave host: %s", b)
	}
}
