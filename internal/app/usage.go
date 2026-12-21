package app

import (
	"errors"
	"time"

	"infer-hub/internal/config"
	"infer-hub/internal/logparse"
	"infer-hub/internal/supervisor"
	"infer-hub/internal/usage"
)

// Token usage events (§3.2).
const (
	EvUsage      = "usage"       // counters changed; Data Usage
	EvUsageError = "usage-error" // usage.json could not be read or written; Data {message}
)

// ProfileUsage is one profile's counters and, when the profile has pricing, the cost estimate.
type ProfileUsage struct {
	usage.Counters
	Cost *float64 `json:"cost,omitempty"`
}

// RunUsage counts the requests of the current (or last) server run.
type RunUsage struct {
	ProfileID string `json:"profileId"`
	usage.Counters
	Cost *float64 `json:"cost,omitempty"`
}

// Usage is the payload of GET /api/usage and of EvUsage events.
type Usage struct {
	Profiles map[string]ProfileUsage `json:"profiles"` // only profiles with counters
	Run      *RunUsage               `json:"run,omitempty"`
}

// Energy (Stage 38) reaches usage.json at most every energyPushEvery (and with requests and at
// stop), and the usage event at most every energyEmitEvery, so an idle server does not write
// the file every 2 s.
const (
	energyPushEvery = time.Minute
	energyEmitEvery = 10 * time.Second
)

// energyPending is run energy not yet added to the usage store.
type energyPending struct {
	profileID       string
	totalWh, reqWh  float64
	pushed, emitted time.Time
}

// addEnergy adds GPU energy of the main server to this run's counters and (batched) to the
// profile's. Called only when the GPU reported power, so the counters exist only then.
func (a *App) addEnergy(totalWh, reqWh float64, final bool) {
	now := time.Now()
	runID := ""
	if run := a.sup.Status().Run; run != nil && !final {
		runID = run.ProfileID
	}
	a.mu.Lock()
	p := &a.energyPend
	id := p.profileID
	if runID != "" {
		id = runID
	}
	if id == "" {
		a.mu.Unlock()
		return
	}
	if p.profileID != id && p.profileID != "" && (p.totalWh > 0 || p.reqWh > 0) {
		a.usage.AddEnergy(p.profileID, p.totalWh, p.reqWh, now)
		p.totalWh, p.reqWh = 0, 0
	}
	p.profileID = id
	if a.runUsage == nil || a.runUsage.ProfileID != id {
		a.runUsage = &RunUsage{ProfileID: id}
	}
	a.runUsage.AddEnergyTo(totalWh, reqWh)
	p.totalWh += totalWh
	p.reqWh += reqWh
	push := final || reqWh > 0 || now.Sub(p.pushed) >= energyPushEvery
	emit := final || reqWh > 0 || now.Sub(p.emitted) >= energyEmitEvery
	var t, r float64
	if push {
		t, r = p.totalWh, p.reqWh
		p.totalWh, p.reqWh, p.pushed = 0, 0, now
	}
	if emit {
		p.emitted = now
	}
	a.mu.Unlock()
	if push {
		a.usage.AddEnergy(id, t, r, now)
	}
	if final { // the server stopped: write now, as for the token counters
		if err := a.usage.Flush(); err != nil {
			a.usageError(err)
		}
	}
	if emit {
		a.emit(SrcApp, EvUsage, a.Usage())
	}
}

// pushPendingEnergy adds the energy not yet in the store to it (at shutdown, after the poller
// ended: a sample taken just before the stop may have added energy after the last flush).
func (a *App) pushPendingEnergy() {
	a.mu.Lock()
	p := &a.energyPend
	id, t, r := p.profileID, p.totalWh, p.reqWh
	p.totalWh, p.reqWh = 0, 0
	a.mu.Unlock()
	if id != "" && (t > 0 || r > 0) {
		a.usage.AddEnergy(id, t, r, time.Now())
	}
}

// dropPendingEnergy forgets a profile's energy not yet in the store (reset, delete), so it does
// not come back with the next push.
func (a *App) dropPendingEnergy(id string) {
	a.mu.Lock()
	if a.energyPend.profileID == id {
		a.energyPend.totalWh, a.energyPend.reqWh = 0, 0
	}
	a.mu.Unlock()
}

func (a *App) openUsage() {
	s, err := usage.Open(a.store.UsagePath(), a.opt.UsageInterval)
	s.OnError = a.usageError
	a.usage, a.usageOpenErr = s, err
}

func (a *App) usageError(err error) {
	a.emit(SrcApp, EvUsageError, map[string]any{"message": "token usage: " + err.Error()})
}

// onUsageServerEvent counts finished requests of the main server (called synchronously from
// the supervisor, outside its lock). The tuner's servers have their own supervisors.
func (a *App) onUsageServerEvent(e supervisor.Event) {
	switch {
	case e.Type == supervisor.EvState && e.State == supervisor.Starting:
		a.mu.Lock()
		a.runUsage = nil
		a.mu.Unlock()
	case e.Type == supervisor.EvState && (e.State == supervisor.Stopped || e.State == supervisor.Failed):
		if err := a.usage.Flush(); err != nil {
			a.usageError(err)
		}
	case e.Type == supervisor.EvServer && e.Server != nil && e.Server.Kind == logparse.KindRequestDone && e.Server.Request != nil:
		run := a.sup.Status().Run
		if run == nil || run.ProfileID == "" {
			return
		}
		r, at := e.Server.Request, e.At
		if at.IsZero() {
			at = time.Now()
		}
		a.usage.Add(run.ProfileID, r.PromptTokens, r.CachedTokens, r.OutputTokens, at)
		a.mu.Lock()
		if a.runUsage == nil || a.runUsage.ProfileID != run.ProfileID {
			a.runUsage = &RunUsage{ProfileID: run.ProfileID}
		}
		c := &a.runUsage.Counters
		if c.Requests == 0 {
			c.Since = at
		}
		c.Requests++
		c.PromptTokens += int64(max(r.PromptTokens, 0))
		c.CachedTokens += int64(min(max(r.CachedTokens, 0), max(r.PromptTokens, 0)))
		c.OutputTokens += int64(max(r.OutputTokens, 0))
		c.LastAt = at
		a.mu.Unlock()
		a.emit(SrcApp, EvUsage, a.Usage())
	}
}

// Usage returns all profiles' counters with cost estimates and the current run's counters.
func (a *App) Usage() Usage {
	pricing := map[string]*config.Pricing{}
	if ps, err := a.store.Profiles(); err == nil {
		for _, p := range ps {
			pricing[p.ID] = p.Pricing
		}
	}
	cost := func(id string, c usage.Counters) *float64 {
		if v, ok := usage.Cost(c, pricing[id]); ok {
			return &v
		}
		return nil
	}
	out := Usage{Profiles: map[string]ProfileUsage{}}
	all := a.usage.All()
	a.mu.Lock()
	if p := a.energyPend; p.profileID != "" && (p.totalWh > 0 || p.reqWh > 0) { // not yet in the store
		c := all[p.profileID]
		c.AddEnergyTo(p.totalWh, p.reqWh)
		all[p.profileID] = c
	}
	a.mu.Unlock()
	for id, c := range all {
		out.Profiles[id] = ProfileUsage{Counters: c, Cost: cost(id, c)}
	}
	a.mu.Lock()
	if a.runUsage != nil {
		r := *a.runUsage
		out.Run = &r
	}
	a.mu.Unlock()
	if out.Run != nil {
		out.Run.Cost = cost(out.Run.ProfileID, out.Run.Counters)
	}
	return out
}

// ResetUsage clears a profile's counters (the current run's counters are kept).
func (a *App) ResetUsage(id string) (Usage, *Error) {
	if _, err := a.store.Profile(id); errors.Is(err, config.ErrNotFound) {
		return Usage{}, errf(404, KindNotFound, "no profile %q", id)
	} else if err != nil {
		return Usage{}, errf(500, "", "%v", err)
	}
	a.dropPendingEnergy(id)
	if err := a.usage.Reset(id); err != nil {
		return Usage{}, errf(500, "", "%v", err)
	}
	u := a.Usage()
	a.emit(SrcApp, EvUsage, u)
	return u, nil
}
