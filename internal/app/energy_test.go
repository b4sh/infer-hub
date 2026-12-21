package app

import (
	"math"
	"testing"
	"time"
)

var t0 = time.Date(2026, 12, 21, 12, 0, 0, 0, time.UTC)

func sec(s float64) time.Time { return t0.Add(time.Duration(s * float64(time.Second))) }

func near(t *testing.T, name string, got, want float64) {
	t.Helper()
	if math.Abs(got-want) > 1e-9 {
		t.Fatalf("%s: got %v, want %v", name, got, want)
	}
}

// feed gives the meter one sample per entry (NaN = no power) every 2 s from t0 and returns the
// totals it reported.
func feed(m *energyMeter, watts ...float64) (total, req float64) {
	for i, w := range watts {
		var p *float64
		if !math.IsNaN(w) {
			p = &w
		}
		a, b := m.addSample(sec(float64(2*i)), p)
		total += a
		req += b
	}
	return
}

func TestSegmentWh(t *testing.T) {
	near(t, "constant", segmentWh(sec(0), 360, sec(10), 360), 1)
	near(t, "ramp", segmentWh(sec(0), 0, sec(10), 720), 1)
	near(t, "gap", segmentWh(sec(0), 360, sec(10.5), 360), 0)
	near(t, "backwards", segmentWh(sec(2), 360, sec(0), 360), 0)
}

func TestMeterTotal(t *testing.T) {
	var m energyMeter
	total, _ := feed(&m, 360, 360, 360, 360) // 6 s at 360 W = 0.6 Wh
	near(t, "constant", total, 0.6)

	m = energyMeter{}
	total, _ = feed(&m, 0, 360, 720) // ramp 0..720 W over 4 s = 0.4 Wh
	near(t, "ramp", total, 0.4)

	m = energyMeter{}
	total, _ = feed(&m, 360, math.NaN(), 360, 360) // the sample without power breaks the chain
	near(t, "no power", total, 0.2)

	m = energyMeter{}
	m.addSample(sec(0), fp(360))
	a, _ := m.addSample(sec(12), fp(360)) // missed readings: gap > 10 s
	b, _ := m.addSample(sec(14), fp(360))
	near(t, "gap", a, 0)
	near(t, "after gap", b, 0.2)
}

func TestRequestDuration(t *testing.T) {
	cases := []struct {
		s    RequestSample
		want time.Duration
	}{
		{RequestSample{TotalMs: 1500, TTFTms: 100, OutputTokens: 1000, DecodeTokS: 10}, 1500 * time.Millisecond},
		{RequestSample{PrefillMs: 800, TTFTms: 400, OutputTokens: 100, DecodeTokS: 50}, 2800 * time.Millisecond},
		{RequestSample{TTFTms: 200, OutputTokens: 100, DecodeTokS: 100}, 1200 * time.Millisecond},
		{RequestSample{OutputTokens: 100, DecodeTokS: 100}, time.Second},
		{RequestSample{TTFTms: 300}, 300 * time.Millisecond},
		{RequestSample{OutputTokens: 100}, 0},
		{RequestSample{}, 0},
	}
	for i, c := range cases {
		if got := requestDuration(c.s); got != c.want {
			t.Fatalf("%d: %v, want %v", i, got, c.want)
		}
	}
}

func TestMeterRequests(t *testing.T) {
	// 0..10 s at 360 W (0.1 Wh per s). A request from 3 to 7 s is counted at the sample at 8 s.
	m := energyMeter{}
	feed(&m, 360, 360, 360, 360) // samples at 0, 2, 4, 6
	m.addRequest(sec(7), 4*time.Second)
	_, r := m.addSample(sec(8), fp(360))
	near(t, "one request", r, 0.4)

	// two overlapping requests 1..5 and 3..7 count 1..7 once; a separate one 8..9 adds its own
	m = energyMeter{}
	m.addSample(sec(0), fp(360))
	m.addRequest(sec(5), 4*time.Second)
	m.addRequest(sec(7), 4*time.Second)
	m.addRequest(sec(9), time.Second)
	m.addRequest(sec(9), time.Second) // fully inside a counted interval: nothing
	r = 0
	for i := 1; i <= 5; i++ { // 2..10 s
		_, x := m.addSample(sec(float64(2*i)), fp(360))
		r += x
	}
	near(t, "overlap", r, 0.7)

	// a GPU without power: requests keep nothing (no growing list)
	m = energyMeter{}
	for i := 0; i < 100; i++ {
		m.addSample(sec(float64(2*i)), nil)
		m.addRequest(sec(float64(2*i+1)), time.Second)
	}
	if len(m.pending) != 0 || m.flush() != 0 {
		t.Fatalf("pending without power: %d", len(m.pending))
	}

	// no duration: no energy
	m = energyMeter{}
	m.addRequest(sec(4), 0)
	_, r = feed(&m, 360, 360, 360)
	near(t, "no duration", r, 0)

	// an interval older than the first sample starts at it; flush cuts at the last sample
	m = energyMeter{}
	m.addSample(sec(10), fp(360))
	m.addSample(sec(12), fp(360))
	m.addRequest(sec(13), 8*time.Second) // 5..13 s
	near(t, "flush", m.flush(), 0.2)     // 10..12 s
	near(t, "flushed once", m.flush(), 0)

	// a ramp: 0 W at 0 s to 720 W at 4 s; request 2..4 s = 0.3 Wh
	m = energyMeter{}
	m.addSample(sec(0), fp(0))
	m.addSample(sec(4), fp(720))
	m.addRequest(sec(4), 2*time.Second)
	_, r = m.addSample(sec(6), fp(720))
	near(t, "ramp", r, 0.3)
}
