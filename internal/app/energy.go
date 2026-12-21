package app

import (
	"time"
)

// Energy of a run from the GPU's board power samples (Stage 38, §5.3). Pure: the meter gets
// samples and finished requests and returns the energy they add; the app keeps the totals.

const (
	// MaxPowerGap: two power samples further apart than this add no energy (missed readings).
	MaxPowerGap = 10 * time.Second
	// maxEnergyPoints caps the cumulative curve used for request intervals (1 h at 2 s).
	maxEnergyPoints = 1800
)

// segmentWh is the energy between two power samples (trapezoid); 0 for a gap over MaxPowerGap or
// samples out of order.
func segmentWh(t0 time.Time, w0 float64, t1 time.Time, w1 float64) float64 {
	dt := t1.Sub(t0)
	if dt <= 0 || dt > MaxPowerGap {
		return 0
	}
	return (w0 + w1) / 2 * dt.Hours()
}

// requestDuration is how long a request ran (§5.3): the log's total time, else prefill time (or
// TTFT) plus output tokens at the decode rate; 0 when the sample has neither.
func requestDuration(s RequestSample) time.Duration {
	if s.TotalMs > 0 {
		return time.Duration(s.TotalMs * float64(time.Millisecond))
	}
	first := s.PrefillMs
	if first <= 0 {
		first = s.TTFTms
	}
	ms := first
	if s.OutputTokens > 0 && s.DecodeTokS > 0 {
		ms += float64(s.OutputTokens) / s.DecodeTokS * 1000
	}
	if ms <= 0 {
		return 0
	}
	return time.Duration(ms * float64(time.Millisecond))
}

type energyPoint struct {
	at     time.Time
	w      float64 // power at this sample
	wh     float64 // cumulative energy of the run at this sample
	linked bool    // the segment from the previous point was counted (no gap, chain not broken)
}

type interval struct{ from, to time.Time }

// energyMeter integrates power samples into the run total and the energy spent on requests.
type energyMeter struct {
	curve   []energyPoint // cumulative energy at each power sample, chain broken by gaps
	hasLast bool
	lastAt  time.Time
	lastW   float64
	totalWh float64
	covered time.Time  // end of the last counted request interval
	pending []interval // request intervals not yet covered by a later sample
}

// addSample takes one sample (w nil: the GPU gave no power, which breaks the chain) and returns
// the energy it adds to the run total and to requests whose interval it closes.
func (m *energyMeter) addSample(at time.Time, w *float64) (totalWh, requestWh float64) {
	if w == nil {
		m.hasLast = false
		return 0, 0
	}
	linked := false
	if m.hasLast {
		totalWh = segmentWh(m.lastAt, m.lastW, at, *w)
		linked = at.Sub(m.lastAt) > 0 && at.Sub(m.lastAt) <= MaxPowerGap
	}
	m.totalWh += totalWh
	m.hasLast, m.lastAt, m.lastW = true, at, *w
	m.curve = pushCapped(m.curve, energyPoint{at, *w, m.totalWh, linked}, maxEnergyPoints)
	return totalWh, m.settle(at)
}

// addRequest records a request that ended at end and ran for dur. Time shared with an earlier
// counted request counts once. Its energy comes with the first sample at or after end (or flush).
// Before the first power sample (the poller samples at once at start) nothing is kept.
func (m *energyMeter) addRequest(end time.Time, dur time.Duration) {
	if dur <= 0 || len(m.curve) == 0 { // no power sample yet (a GPU without power): nothing to count
		return
	}
	from := end.Add(-dur)
	if from.Before(m.covered) {
		from = m.covered
	}
	if !from.Before(end) {
		return
	}
	m.covered = end
	m.pending = append(m.pending, interval{from, end})
}

// settle returns the energy of the pending intervals that end at or before at.
func (m *energyMeter) settle(at time.Time) float64 {
	var wh float64
	keep := m.pending[:0]
	for _, iv := range m.pending {
		if iv.to.After(at) {
			keep = append(keep, iv)
			continue
		}
		wh += m.between(iv.from, iv.to)
	}
	m.pending = keep
	return wh
}

// flush returns the energy of all pending intervals, cut at the last sample (server stopped).
func (m *energyMeter) flush() float64 {
	var wh float64
	for _, iv := range m.pending {
		wh += m.between(iv.from, iv.to)
	}
	m.pending = nil
	return wh
}

// between is the cumulative curve's rise over [from, to] (power linear between samples); the
// interval is clamped to the kept samples.
func (m *energyMeter) between(from, to time.Time) float64 {
	d := m.at(to) - m.at(from)
	if d < 0 {
		return 0
	}
	return d
}

// at is the cumulative energy at t, with power linear between two linked samples (held flat
// before the first and after the last sample; a gap adds nothing).
func (m *energyMeter) at(t time.Time) float64 {
	c := m.curve
	if len(c) == 0 {
		return 0
	}
	if !t.After(c[0].at) {
		return c[0].wh
	}
	for i := 1; i < len(c); i++ {
		if t.After(c[i].at) {
			continue
		}
		a, b := c[i-1], c[i]
		if !b.linked {
			return a.wh
		}
		frac := float64(t.Sub(a.at)) / float64(b.at.Sub(a.at))
		wt := a.w + (b.w-a.w)*frac
		return a.wh + (a.w+wt)/2*t.Sub(a.at).Hours()
	}
	return c[len(c)-1].wh
}
