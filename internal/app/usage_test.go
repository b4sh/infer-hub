package app

import (
	"context"
	"encoding/json"
	"math"
	"os"
	"strings"
	"testing"
	"time"

	"infer-hub/internal/config"
	"infer-hub/internal/gpu"
	"infer-hub/internal/supervisor"
	"infer-hub/internal/testsrv"
	"infer-hub/internal/usage"
)

// The fake server prints FAKE_REQUESTS "done" lines after it is ready: prompt 204, output 400,
// cache 0 each.
func TestUsageCounting(t *testing.T) {
	e := newEnv(t, true, "FAKE_REQUESTS=5")
	pv, err := e.app.Profile("m-default")
	if err != nil {
		t.Fatal(err)
	}
	p := pv.Profile
	p.Pricing = &config.Pricing{InPerMTok: 1, OutPerMTok: 2}
	if _, err := e.app.PutProfile(p.ID, p); err != nil {
		t.Fatal(err)
	}
	if u := e.app.Usage(); len(u.Profiles) != 0 || u.Run != nil {
		t.Fatalf("fresh: %+v", u)
	}

	start := func() {
		t.Helper()
		if err := e.app.StartServer("m-default"); err != nil {
			t.Fatal(err)
		}
		e.waitState(t, supervisor.Ready)
	}
	start()
	waitFor(t, "5 counted requests", func() bool { return e.app.Usage().Profiles["m-default"].Requests == 5 })
	u := e.app.Usage()
	pu := u.Profiles["m-default"]
	if pu.PromptTokens != 1020 || pu.OutputTokens != 2000 || pu.CachedTokens != 0 || pu.Since.IsZero() || pu.LastAt.Before(pu.Since) {
		t.Fatalf("profile: %+v", pu)
	}
	wantCost := (1020*1.0 + 2000*2.0) / 1e6
	if pu.Cost == nil || math.Abs(*pu.Cost-wantCost) > 1e-12 {
		t.Fatalf("cost %v, want %v", pu.Cost, wantCost)
	}
	if u.Run == nil || u.Run.ProfileID != "m-default" || u.Run.Requests != 5 || u.Run.OutputTokens != 2000 || u.Run.Cost == nil {
		t.Fatalf("run: %+v", u.Run)
	}
	// the event is emitted after the counter changes: wait for the fifth one too
	waitFor(t, "5 usage events", func() bool { return len(e.events.find(SrcApp, EvUsage)) >= 5 })
	evs := e.events.find(SrcApp, EvUsage)
	if len(evs) != 5 {
		t.Fatalf("usage events %d", len(evs))
	}
	if last := evs[len(evs)-1].Data.(Usage); last.Profiles["m-default"].Requests != 5 {
		t.Fatalf("last event: %+v", last)
	}

	// stopping writes usage.json at once (the debounce interval is 5 s)
	e.app.StopServer()
	e.waitState(t, supervisor.Stopped)
	b, rerr := os.ReadFile(e.store.UsagePath())
	if rerr != nil || !strings.Contains(string(b), `"requests": 5`) {
		t.Fatalf("usage.json after stop: %s %v", b, rerr)
	}

	// a new app on the same config dir starts with the stored counters
	a2, nerr := New(Options{Store: e.store, Version: "test", ServeEnv: testsrv.Env()})
	if nerr != nil {
		t.Fatal(nerr)
	}
	if got := a2.Usage().Profiles["m-default"]; got.Requests != 5 || got.Cost == nil {
		t.Fatalf("after restart: %+v", got)
	}
	a2.Shutdown()

	// the next run adds to the totals; the run counters start again
	start()
	waitFor(t, "10 counted requests", func() bool { return e.app.Usage().Profiles["m-default"].Requests == 10 })
	if r := e.app.Usage().Run; r == nil || r.Requests != 5 {
		t.Fatalf("second run: %+v", r)
	}
	e.app.StopServer()
	e.waitState(t, supervisor.Stopped)

	// no pricing: counters without cost
	p.Pricing = nil
	if _, err := e.app.PutProfile(p.ID, p); err != nil {
		t.Fatal(err)
	}
	if got := e.app.Usage(); got.Profiles["m-default"].Cost != nil || got.Run.Cost != nil {
		t.Fatalf("cost without pricing: %+v", got)
	}

	// reset clears the profile's totals (written at once), the last run's counters stay
	n := len(e.events.find(SrcApp, EvUsage))
	got, ae := e.app.ResetUsage("m-default")
	if ae != nil || len(got.Profiles) != 0 || got.Run == nil || got.Run.Requests != 5 {
		t.Fatalf("reset: %+v %v", got, ae)
	}
	if len(e.events.find(SrcApp, EvUsage)) != n+1 {
		t.Fatal("no usage event after reset")
	}
	var f struct {
		Profiles map[string]json.RawMessage `json:"profiles"`
	}
	b, _ = os.ReadFile(e.store.UsagePath())
	if err := json.Unmarshal(b, &f); err != nil || len(f.Profiles) != 0 {
		t.Fatalf("usage.json after reset: %s %v", b, err)
	}
	_, ae = e.app.ResetUsage("nope")
	kindOf(t, ae, 404, KindNotFound)
}

func TestUsageDeletedWithProfile(t *testing.T) {
	e := newEnv(t, true)
	if _, err := e.app.CreateProfile(config.NewProfile("x", "m.ninfer")); err != nil {
		t.Fatal(err)
	}
	e.app.usage.Add("x", 10, 0, 5, time.Now())
	e.app.usage.Add("m-default", 10, 0, 5, time.Now())
	if err := e.app.DeleteProfile("x"); err != nil {
		t.Fatal(err)
	}
	u := e.app.Usage()
	if _, ok := u.Profiles["x"]; ok || u.Profiles["m-default"].Requests != 1 {
		t.Fatalf("%+v", u)
	}
	b, _ := os.ReadFile(e.store.UsagePath())
	if strings.Contains(string(b), `"x"`) || !strings.Contains(string(b), `"m-default"`) {
		t.Fatalf("usage.json: %s", b)
	}
}

func TestUsageBrokenFile(t *testing.T) {
	e := newEnv(t, true)
	if err := os.WriteFile(e.store.UsagePath(), []byte("{broken"), 0o644); err != nil {
		t.Fatal(err)
	}
	rec := &recorder{}
	a2, err := New(Options{Store: e.store, Version: "test", OnEvent: rec.add})
	if err != nil {
		t.Fatal("a broken usage.json must not stop the app:", err)
	}
	defer a2.Shutdown()
	a2.Init(t.Context())
	evs := rec.find(SrcApp, EvUsageError)
	if len(evs) != 1 || !strings.Contains(evs[0].Data.(map[string]any)["message"].(string), "usage.json is not valid") {
		t.Fatalf("events %+v", evs)
	}
	if u := a2.Usage(); len(u.Profiles) != 0 {
		t.Fatalf("%+v", u)
	}
	if b, _ := os.ReadFile(e.store.UsagePath() + ".bad"); string(b) != "{broken" {
		t.Fatalf("broken file not kept: %q", b)
	}
}

// A usage.json of a newer version is never overwritten (an older exe started on the same config).
func TestUsageNewerSchemaKept(t *testing.T) {
	e := newEnv(t, true)
	body := `{"schema":3,"profiles":{"m-default":{"requests":7}}}`
	if err := os.WriteFile(e.store.UsagePath(), []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	rec := &recorder{}
	a2, err := New(Options{Store: e.store, Version: "test", OnEvent: rec.add})
	if err != nil {
		t.Fatal(err)
	}
	a2.Init(t.Context())
	if evs := rec.find(SrcApp, EvUsageError); len(evs) != 1 {
		t.Fatalf("events %+v", evs)
	}
	a2.usage.Add("m-default", 10, 0, 5, time.Now())
	if _, e := a2.ResetUsage("m-default"); e != nil {
		t.Fatal(e)
	}
	a2.Shutdown()
	if b, _ := os.ReadFile(e.store.UsagePath()); string(b) != body {
		t.Fatalf("usage.json overwritten: %s", b)
	}
}

// Stage 38.4: with a GPU that reports power the run and the profile get energy counters (in the
// API, the events and usage.json, kept across an app restart); without power there are none.
func TestUsageEnergy(t *testing.T) {
	e := newEnv(t, true, "FAKE_REQUESTS=3")
	e.app.opt.GPUs = func(context.Context) ([]gpu.GPU, error) {
		return []gpu.GPU{{Name: "Fake GPU", TotalMiB: 16000, UsedMiB: 1000, PowerW: fp(360), PowerLimitW: fp(400)}}, nil
	}
	e.app.opt.VRAMInterval = 20 * time.Millisecond
	if err := e.app.StartServer("m-default"); err != nil {
		t.Fatal(err)
	}
	e.waitState(t, supervisor.Ready)
	waitFor(t, "run energy and 3 requests", func() bool {
		r := e.app.Usage().Run
		return r != nil && r.Requests == 3 && r.EnergyWh != nil && *r.EnergyWh > 0
	})
	time.Sleep(300 * time.Millisecond) // more samples: the energy grows while the server idles
	e.app.StopServer()
	e.waitState(t, supervisor.Stopped)
	// the last flush is synchronous with the stop: the file already has the run's energy
	u := e.app.Usage()
	var f struct {
		Profiles map[string]usage.Counters `json:"profiles"`
	}
	b, _ := os.ReadFile(e.store.UsagePath())
	if err := json.Unmarshal(b, &f); err != nil || f.Profiles["m-default"].EnergyWh == nil ||
		math.Abs(*f.Profiles["m-default"].EnergyWh-*u.Run.EnergyWh) > 1e-9 {
		t.Fatalf("usage.json at stop: %s (run %v)", b, u.Run)
	}
	r, p := u.Run, u.Profiles["m-default"]
	if r.EnergyWh == nil || r.RequestEnergyWh == nil || p.EnergyWh == nil || p.RequestEnergyWh == nil {
		t.Fatalf("run %+v profile %+v", r, p)
	}
	// 360 W = 0.1 Wh per s; the run lasted at least 0.3 s; requests take part of it
	if *r.EnergyWh < 0.03 || *r.RequestEnergyWh > *r.EnergyWh || math.Abs(*p.EnergyWh-*r.EnergyWh) > 1e-9 ||
		math.Abs(*p.RequestEnergyWh-*r.RequestEnergyWh) > 1e-9 {
		t.Fatalf("run %v/%v profile %v/%v", *r.EnergyWh, *r.RequestEnergyWh, *p.EnergyWh, *p.RequestEnergyWh)
	}
	evs := e.events.find(SrcApp, EvUsage)
	if last := evs[len(evs)-1].Data.(Usage); last.Run == nil || last.Run.EnergyWh == nil {
		t.Fatalf("last usage event without energy: %+v", last.Run)
	}
	a2, err := New(Options{Store: e.store, Version: "test", ServeEnv: testsrv.Env()})
	if err != nil {
		t.Fatal(err)
	}
	if got := a2.Usage().Profiles["m-default"]; got.EnergyWh == nil || math.Abs(*got.EnergyWh-*p.EnergyWh) > 1e-9 {
		t.Fatalf("after restart: %+v", got)
	}
	a2.Shutdown()

	// reset clears them
	if got, ae := e.app.ResetUsage("m-default"); ae != nil || len(got.Profiles) != 0 {
		t.Fatalf("reset: %+v %v", got, ae)
	}
}

func TestUsageNoEnergyWithoutPower(t *testing.T) {
	e := newEnv(t, true, "FAKE_REQUESTS=2") // newEnv's GPU reports no power
	e.app.opt.VRAMInterval = 20 * time.Millisecond
	if err := e.app.StartServer("m-default"); err != nil {
		t.Fatal(err)
	}
	e.waitState(t, supervisor.Ready)
	waitFor(t, "2 requests and VRAM samples", func() bool {
		r := e.app.Usage().Run
		return r != nil && r.Requests == 2 && len(e.app.Metrics().VRAM) > 3
	})
	e.app.StopServer()
	e.waitState(t, supervisor.Stopped)
	b, _ := json.Marshal(e.app.Usage())
	f, _ := os.ReadFile(e.store.UsagePath())
	if strings.Contains(string(b), "nergy") || strings.Contains(string(f), "nergy") {
		t.Fatalf("energy without power: %s\n%s", b, f)
	}
}

// Review fix: a reset (or delete) while the server runs also drops the energy not yet in the
// store, so the profile's counters are empty at once and it does not come back.
func TestUsageEnergyResetWhileRunning(t *testing.T) {
	e := newEnv(t, true, "FAKE_REQUESTS=1")
	e.app.opt.GPUs = func(context.Context) ([]gpu.GPU, error) {
		return []gpu.GPU{{Name: "Fake GPU", TotalMiB: 16000, PowerW: fp(360)}}, nil
	}
	e.app.opt.VRAMInterval = 10 * time.Millisecond
	if err := e.app.StartServer("m-default"); err != nil {
		t.Fatal(err)
	}
	e.waitState(t, supervisor.Ready)
	waitFor(t, "a counted request", func() bool { return e.app.Usage().Profiles["m-default"].Requests == 1 })
	waitFor(t, "energy not yet pushed", func() bool {
		e.app.mu.Lock()
		defer e.app.mu.Unlock()
		return e.app.energyPend.totalWh > 0
	})
	got, ae := e.app.ResetUsage("m-default")
	if ae != nil {
		t.Fatal(ae)
	}
	if _, ok := got.Profiles["m-default"]; ok {
		t.Fatalf("counters right after reset: %+v", got.Profiles["m-default"])
	}
	e.app.StopServer()
	e.waitState(t, supervisor.Stopped)
	// only energy after the reset is counted: less than the run's total
	p, r := e.app.Usage().Profiles["m-default"], e.app.Usage().Run
	if p.EnergyWh == nil || *p.EnergyWh >= *r.EnergyWh || p.Requests != 0 {
		t.Fatalf("after reset: profile %+v run %+v", p, r)
	}
}

// Energy a late sample added after the stop's flush is written at shutdown, not lost.
func TestUsageEnergyPendingAtShutdown(t *testing.T) {
	e := newEnv(t, true)
	e.app.mu.Lock()
	e.app.energyPend = energyPending{profileID: "m-default", totalWh: 0.25, reqWh: 0.1}
	e.app.mu.Unlock()
	e.app.Shutdown()
	b, _ := os.ReadFile(e.store.UsagePath())
	if !strings.Contains(string(b), `"energyWh": 0.25,`) || !strings.Contains(string(b), `"requestEnergyWh": 0.1,`) {
		t.Fatalf("usage.json after shutdown: %s", b)
	}
}
