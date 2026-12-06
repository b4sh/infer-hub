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
	for id, c := range a.usage.All() {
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
	if err := a.usage.Reset(id); err != nil {
		return Usage{}, errf(500, "", "%v", err)
	}
	u := a.Usage()
	a.emit(SrcApp, EvUsage, u)
	return u, nil
}
