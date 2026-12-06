package app

import (
	"encoding/json"
	"testing"
	"time"

	"infer-hub/internal/proxy"
)

// Stage 24.4: decode-live from the proxy reaches the SSE subscribers unchanged, source proxy.
func TestDecodeLiveForwarded(t *testing.T) {
	e := newEnv(t, false)
	ch, cancel := e.app.Subscribe()
	defer cancel()
	e.app.onProxyEvent(proxy.Event{Type: proxy.EventDecodeLive, ID: 7, Chunks: 42, TokS: 31.5})
	e.app.onProxyEvent(proxy.Event{Type: proxy.EventDecodeLive, ID: 7, Chunks: 50, TokS: 30.25, Done: true})
	var got []Event
	timeout := time.After(2 * time.Second)
	for len(got) < 2 {
		select {
		case ev := <-ch:
			if ev.Type == proxy.EventDecodeLive {
				got = append(got, ev)
			}
		case <-timeout:
			t.Fatalf("got %d decode-live events", len(got))
		}
	}
	for i, want := range []string{`{"type":"decode-live","id":7,"chunks":42,"tokS":31.5}`,
		`{"type":"decode-live","id":7,"chunks":50,"tokS":30.25,"done":true}`} {
		ev := got[i]
		if ev.Source != SrcProxy {
			t.Fatalf("source %q", ev.Source)
		}
		d, ok := ev.Data.(proxy.Event)
		if !ok {
			t.Fatalf("data %T", ev.Data)
		}
		d.At = time.Time{}
		b, _ := json.Marshal(d)
		var m map[string]any
		json.Unmarshal(b, &m)
		delete(m, "at")
		b, _ = json.Marshal(m)
		var w map[string]any
		json.Unmarshal([]byte(want), &w)
		wb, _ := json.Marshal(w)
		if string(b) != string(wb) {
			t.Fatalf("event %d: %s, want %s", i, b, wb)
		}
	}
}

// Stage 24.10: which profiles have one token per chunk.
func TestLiveMode(t *testing.T) {
	for _, tc := range []struct {
		basalt bool
		spec   any
		want   proxy.LiveMode
	}{
		{true, nil, proxy.LiveExact},
		{true, json.Number("4"), proxy.LiveExact},
		{false, "none", proxy.LiveExact},
		{false, nil, proxy.LiveLearn}, // server default
		{false, "mtp", proxy.LiveLearn},
		{false, "dflash2", proxy.LiveLearn},
		{false, "dspark", proxy.LiveLearnSolo},
	} {
		if got := liveMode(tc.basalt, tc.spec); got != tc.want {
			t.Errorf("basalt %v spec %v: mode %v, want %v", tc.basalt, tc.spec, got, tc.want)
		}
	}
}
