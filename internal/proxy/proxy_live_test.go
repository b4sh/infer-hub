package proxy

import (
	"bufio"
	"context"
	"fmt"
	"io"
	"math"
	"net/http"
	"strings"
	"sync"
	"testing"
	"time"
)

// Stage 24.3: decode-live events from the proxy.

// safeClock is a fake clock read from the proxy's goroutines.
type safeClock struct {
	mu sync.Mutex
	t  time.Time
}

func (c *safeClock) now() time.Time { c.mu.Lock(); defer c.mu.Unlock(); return c.t }
func (c *safeClock) add(d time.Duration) {
	c.mu.Lock()
	c.t = c.t.Add(d)
	c.mu.Unlock()
}

// manualTickers hands each live counter a tick channel the test drives.
type manualTickers struct {
	mu   sync.Mutex
	list []chan time.Time
	new  chan chan time.Time
	acks chan struct{}
}

func newManualTickers(p *Proxy) *manualTickers {
	m := &manualTickers{new: make(chan chan time.Time, 16), acks: make(chan struct{}, 16)}
	p.liveTicked = func() { m.acks <- struct{}{} }
	p.newTicker = func(time.Duration) (<-chan time.Time, func()) {
		c := make(chan time.Time)
		m.mu.Lock()
		m.list = append(m.list, c)
		m.mu.Unlock()
		m.new <- c
		return c, func() {}
	}
	return m
}

// next waits for the ticker of the next streamed response.
func (m *manualTickers) next(t *testing.T) chan time.Time {
	t.Helper()
	select {
	case c := <-m.new:
		return c
	case <-time.After(2 * time.Second):
		t.Fatal("no live ticker started")
		return nil
	}
}

// tick sends one tick and waits until it was handled (its event, if any, emitted).
func (m *manualTickers) tick(t *testing.T, c chan time.Time) {
	t.Helper()
	select {
	case c <- time.Time{}:
	case <-time.After(2 * time.Second):
		t.Fatal("tick not taken")
	}
	select {
	case <-m.acks:
	case <-time.After(2 * time.Second):
		t.Fatal("tick not handled")
	}
}

// scripted is a fake upstream streaming the lines the test sends; closing the channel ends it.
func scripted(t *testing.T) (*upstream, func() chan string) {
	streams := make(chan chan string, 4)
	up := newUpstream(t, func(w http.ResponseWriter, r *http.Request, body []byte, n int) {
		if !strings.Contains(string(body), `"stream":true`) {
			okJSON(w, "hello there")
			return
		}
		lines := make(chan string)
		streams <- lines
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(200)
		w.(http.Flusher).Flush()
		for {
			select {
			case l, ok := <-lines:
				if !ok {
					return
				}
				io.WriteString(w, l)
				w.(http.Flusher).Flush()
			case <-r.Context().Done():
				return
			}
		}
	})
	return up, func() chan string {
		select {
		case l := <-streams:
			return l
		case <-time.After(2 * time.Second):
			t.Fatal("upstream got no stream request")
			return nil
		}
	}
}

// liveClient reads a streamed response line by line.
type liveClient struct {
	resp *http.Response
	r    *bufio.Reader
}

func startStream(t *testing.T, ctx context.Context, url string) *liveClient {
	t.Helper()
	req, _ := http.NewRequestWithContext(ctx, "POST", url+"/v1/chat/completions", strings.NewReader(`{"stream":true,"messages":[]}`))
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { resp.Body.Close() })
	return &liveClient{resp: resp, r: bufio.NewReader(resp.Body)}
}

// send writes one SSE line upstream and waits until the client has it (so the proxy counted it).
func (c *liveClient) send(t *testing.T, up chan string, line string) {
	t.Helper()
	up <- line + "\n\n"
	got, err := c.r.ReadString('\n')
	if err != nil || got != line+"\n" {
		t.Fatalf("client read %q, %v; want %q", got, err, line)
	}
	c.r.ReadString('\n') // blank line
}

func (c *liveClient) end(t *testing.T, up chan string) {
	t.Helper()
	close(up)
	io.Copy(io.Discard, c.r)
}

func liveOf(ev *events, id uint64) []Event {
	var out []Event
	for _, e := range ev.of(EventDecodeLive) {
		if e.ID == id {
			out = append(out, e)
		}
	}
	return out
}

func waitDone(t *testing.T, ev *events, n int) []Event {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for {
		var done []Event
		for _, e := range ev.of(EventDecodeLive) {
			if e.Done {
				done = append(done, e)
			}
		}
		if len(done) >= n {
			return done
		}
		if time.Now().After(deadline) {
			t.Fatalf("%d final decode-live events, want %d", len(done), n)
		}
		time.Sleep(5 * time.Millisecond)
	}
}

const timingsLine = `data: {"choices":[{"delta":{},"finish_reason":"stop","index":0}],"timings":{"predicted_n":%d,"predicted_per_second":%v}}`

func content(s string) string {
	return `data: {"choices":[{"delta":{"content":"` + s + `"},"index":0}]}`
}

func newLiveProxy(t *testing.T, upURL string) (*Proxy, string, *events, *safeClock, *manualTickers) {
	clk := &safeClock{t: time.Date(2026, 12, 6, 12, 0, 0, 0, time.UTC)}
	p, base, ev := newProxy(t, upURL, func(o *Options) { o.Now = clk.now })
	return p, base, ev, clk, newManualTickers(p)
}

func TestDecodeLivePacedStream(t *testing.T) {
	up, nextStream := scripted(t)
	p, base, ev, clk, tk := newLiveProxy(t, up.URL)
	c := startStream(t, context.Background(), base)
	lines, ticks := nextStream(), tk.next(t)

	c.send(t, lines, `data: {"choices":[{"delta":{"role":"assistant","content":""},"index":0}]}`)
	tk.tick(t, ticks) // prefill: nothing counted
	c.send(t, lines, content("a"))
	tk.tick(t, ticks) // one chunk: no value
	if got := ev.of(EventDecodeLive); len(got) != 0 {
		t.Fatalf("events before a value: %+v", got)
	}
	clk.add(100 * time.Millisecond)
	c.send(t, lines, content("b"))
	clk.add(100 * time.Millisecond)
	c.send(t, lines, content("c"))
	tk.tick(t, ticks) // 3 chunks over 200 ms = 10 tok/s
	clk.add(time.Second)
	tk.tick(t, ticks) // idle stream: still updated, same value
	got := ev.of(EventDecodeLive)
	if len(got) != 2 {
		t.Fatalf("%d events, want 2: %+v", len(got), got)
	}
	for _, e := range got {
		if e.Done || e.Chunks != 3 || math.Abs(e.TokS-10) > 1e-9 || e.ID == 0 {
			t.Errorf("event %+v, want 3 chunks at 10 tok/s", e)
		}
	}
	c.send(t, lines, fmt.Sprintf(timingsLine, 30, 42.5))
	c.send(t, lines, "data: [DONE]")
	c.end(t, lines)
	done := waitDone(t, ev, 1)
	if d := done[0]; d.Chunks != 3 || d.TokS != 42.5 || d.ID != got[0].ID {
		t.Errorf("final %+v, want 3 chunks, the server's 42.5 tok/s, id %d", d, got[0].ID)
	}
	if n := len(liveOf(ev, got[0].ID)); n != 3 {
		t.Errorf("%d events for the request, want 3", n)
	}
	if r := p.LiveRatio(); r != 1 {
		t.Errorf("ratio %v after a 30-token stream, want 1 (too short to learn from)", r)
	}
}

// A long stream's tokens per chunk scale the next stream; a short one is ignored; a new start forgets it.
func TestDecodeLiveRatio(t *testing.T) {
	up, nextStream := scripted(t)
	p, base, ev, clk, tk := newLiveProxy(t, up.URL)
	p.SetLiveMode(LiveLearn)

	// run streams n content chunks 100 ms apart, then timings when predicted > 0
	run := func(n, predicted int) Event {
		t.Helper()
		c := startStream(t, context.Background(), base)
		lines, _ := nextStream(), tk.next(t)
		for i := 0; i < n; i++ {
			c.send(t, lines, content("x"))
			clk.add(100 * time.Millisecond)
		}
		if predicted > 0 {
			c.send(t, lines, fmt.Sprintf(timingsLine, predicted, 50.0))
		}
		c.end(t, lines)
		return lastDone(t, ev)
	}

	// no timings and no ratio yet: no value
	if d := run(5, 0); d.TokS != 0 || d.Chunks != 5 {
		t.Fatalf("final %+v, want no tok/s", d)
	}
	if d := run(10, 64); d.TokS != 50 {
		t.Fatalf("final %+v, want the server's 50 tok/s", d)
	}
	if r := p.LiveRatio(); math.Abs(r-6.4) > 1e-9 {
		t.Fatalf("ratio %v, want 6.4 (64 tokens / 10 chunks)", r)
	}
	run(5, 63) // short: not learnt
	if r := p.LiveRatio(); math.Abs(r-6.4) > 1e-9 {
		t.Fatalf("ratio %v after a short stream, want 6.4", r)
	}
	// the next estimate is scaled: 4 chunks / 0.4 s × 6.4
	if d := run(5, 0); math.Abs(d.TokS-64) > 1e-9 {
		t.Fatalf("scaled final %+v, want 64 tok/s", d)
	}
	run(5, 120) // 24 per chunk, clamped
	if r := p.LiveRatio(); r != liveRatioMax {
		t.Fatalf("ratio %v, want %v (clamped)", r, liveRatioMax)
	}
	run(100, 64) // fewer tokens than chunks: at least 1
	if r := p.LiveRatio(); r != 1 {
		t.Fatalf("ratio %v, want 1", r)
	}
	run(5, 100)
	p.SetLiveMode(LiveLearn)
	if r := p.LiveRatio(); r != 0 {
		t.Fatalf("ratio %v after a new start, want none", r)
	}
	// exact: one token per chunk, nothing learnt (a tool call sends many tokens in few chunks)
	p.SetLiveMode(LiveExact)
	run(5, 100)
	if d := run(5, 0); math.Abs(d.TokS-10) > 1e-9 || p.LiveRatio() != 1 {
		t.Fatalf("exact: final %+v, ratio %v, want 10 tok/s and 1", d, p.LiveRatio())
	}
}

// No live events before the ratio is known; the final one has the server's figure.
func TestDecodeLiveUnknownRatioSilent(t *testing.T) {
	up, nextStream := scripted(t)
	p, base, ev, clk, tk := newLiveProxy(t, up.URL)
	p.SetLiveMode(LiveLearn)
	c := startStream(t, context.Background(), base)
	lines, ticks := nextStream(), tk.next(t)
	for i := 0; i < 5; i++ {
		c.send(t, lines, content("x"))
		clk.add(100 * time.Millisecond)
	}
	tk.tick(t, ticks)
	if got := ev.of(EventDecodeLive); len(got) != 0 {
		t.Fatalf("live events without a ratio: %+v", got)
	}
	c.send(t, lines, fmt.Sprintf(timingsLine, 100, 42.5))
	c.end(t, lines)
	if d := waitDone(t, ev, 1); d[0].TokS != 42.5 {
		t.Fatalf("final %+v, want the server's 42.5", d[0])
	}
}

// Stage 24.9: while two streams decode, DSpark chunks are one token each; other drafters keep
// their ratio. The stream left alone is scaled again and teaches the ratio of its solo part.
func TestDecodeLiveParallelRatio(t *testing.T) {
	for _, tc := range []struct {
		mode          LiveMode
		wantPar       float64 // 10 chunks/s in parallel, ratio 4
		wantRatioNext float64
	}{
		{LiveLearnSolo, 10, 8 /* (85 − 5 parallel) / 10 */},
		{LiveLearn, 40, 85.0 / 15},
	} {
		up, nextStream := scripted(t)
		p, base, ev, clk, tk := newLiveProxy(t, up.URL)
		p.SetLiveMode(tc.mode)
		// learn ratio 4 from a stream alone
		c := startStream(t, context.Background(), base)
		lines, _ := nextStream(), tk.next(t)
		for i := 0; i < 20; i++ {
			c.send(t, lines, content("x"))
		}
		c.send(t, lines, fmt.Sprintf(timingsLine, 80, 50.0))
		c.end(t, lines)
		waitDone(t, ev, 1)
		if r := p.LiveRatio(); r != 4 {
			t.Fatalf("mode %v: ratio %v, want 4", tc.mode, r)
		}

		// b's first chunk comes first, so a is parallel from its first chunk on
		b := startStream(t, context.Background(), base)
		lb, _ := nextStream(), tk.next(t)
		b.send(t, lb, content("x"))
		a := startStream(t, context.Background(), base)
		la, ta := nextStream(), tk.next(t)
		for i := 0; i < 5; i++ {
			if i > 0 {
				clk.add(100 * time.Millisecond)
			}
			a.send(t, la, content("x"))
		}
		tk.tick(t, ta)
		live := ev.of(EventDecodeLive)
		if e := live[len(live)-1]; e.Done || math.Abs(e.TokS-tc.wantPar) > 1e-9 {
			t.Errorf("mode %v: parallel %+v, want %v tok/s", tc.mode, e, tc.wantPar)
		}
		b.end(t, lb)
		waitDone(t, ev, 2)
		for i := 0; i < 10; i++ {
			a.send(t, la, content("x"))
		}
		a.send(t, la, fmt.Sprintf(timingsLine, 85, 50.0))
		a.end(t, la)
		waitDone(t, ev, 3)
		if r := p.LiveRatio(); math.Abs(r-tc.wantRatioNext) > 1e-9 {
			t.Errorf("mode %v: ratio %v after the mixed stream, want %v", tc.mode, r, tc.wantRatioNext)
		}
		p.mu.RLock()
		n := p.liveDecoding
		p.mu.RUnlock()
		if n != 0 {
			t.Errorf("mode %v: %d streams still counted as decoding", tc.mode, n)
		}
	}
}

// lastDone waits for the final event of the newest streamed request.
func lastDone(t *testing.T, ev *events) Event {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for {
		var maxID uint64
		for _, e := range ev.of(EventChatRequest) {
			maxID = max(maxID, e.ID)
		}
		for _, e := range ev.of(EventDecodeLive) {
			if e.Done && e.ID == maxID {
				return e
			}
		}
		if time.Now().After(deadline) {
			t.Fatalf("no final event for request %d", maxID)
		}
		time.Sleep(5 * time.Millisecond)
	}
}

func TestDecodeLiveFinalOnCancel(t *testing.T) {
	up, nextStream := scripted(t)
	_, base, ev, clk, tk := newLiveProxy(t, up.URL)
	ctx, cancel := context.WithCancel(context.Background())
	c := startStream(t, ctx, base)
	lines, _ := nextStream(), tk.next(t)
	c.send(t, lines, content("a"))
	clk.add(200 * time.Millisecond)
	c.send(t, lines, content("b"))
	cancel()
	d := waitDone(t, ev, 1)
	if len(d) != 1 || d[0].Chunks != 2 || math.Abs(d[0].TokS-5) > 1e-9 {
		t.Fatalf("final events %+v, want one with 2 chunks at 5 tok/s", d)
	}
	time.Sleep(50 * time.Millisecond)
	if n := len(waitDone(t, ev, 1)); n != 1 {
		t.Errorf("%d final events, want 1", n)
	}
}

func TestDecodeLiveNotForJSONOrOtherPaths(t *testing.T) {
	up := newUpstream(t, func(w http.ResponseWriter, r *http.Request, body []byte, n int) {
		if strings.HasSuffix(r.URL.Path, "/chat/completions") {
			okJSON(w, "hi")
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, content("a")+"\n\n"+content("b")+"\n\n")
	})
	_, base, ev := newProxy(t, up.URL, nil)
	readAll(t, post(t, base+"/v1/chat/completions", `{"stream":false,"messages":[]}`))
	resp, err := http.Get(base + "/v1/events")
	if err != nil {
		t.Fatal(err)
	}
	readAll(t, resp)
	resp, err = http.Post(base+"/v1/completions", "application/json", strings.NewReader(`{"stream":true}`))
	if err != nil {
		t.Fatal(err)
	}
	readAll(t, resp)
	time.Sleep(50 * time.Millisecond)
	if got := ev.of(EventDecodeLive); len(got) != 0 {
		t.Errorf("decode-live for non-streamed / non-chat responses: %+v", got)
	}
}

// Two streams at once: separate IDs and counters, one final event each.
func TestDecodeLiveParallel(t *testing.T) {
	up, nextStream := scripted(t)
	_, base, ev, clk, tk := newLiveProxy(t, up.URL)
	c1 := startStream(t, context.Background(), base)
	l1, t1 := nextStream(), tk.next(t)
	c2 := startStream(t, context.Background(), base)
	l2, t2 := nextStream(), tk.next(t)
	c1.send(t, l1, content("a"))
	c2.send(t, l2, content("a"))
	clk.add(100 * time.Millisecond)
	c1.send(t, l1, content("b"))
	c2.send(t, l2, content("b"))
	c2.send(t, l2, content("c"))
	tk.tick(t, t1)
	tk.tick(t, t2)
	c1.end(t, l1)
	c2.end(t, l2)
	done := waitDone(t, ev, 2)
	chunks := map[uint64]int{}
	for _, e := range ev.of(EventDecodeLive) {
		if !e.Done {
			if chunks[e.ID] != 0 && chunks[e.ID] != e.Chunks {
				t.Errorf("request %d: chunks %d then %d", e.ID, chunks[e.ID], e.Chunks)
			}
			chunks[e.ID] = e.Chunks
		}
	}
	if len(chunks) != 2 || len(done) != 2 || done[0].ID == done[1].ID {
		t.Fatalf("live %v, final %+v: want two requests", chunks, done)
	}
	for _, d := range done {
		if d.Chunks != chunks[d.ID] {
			t.Errorf("final %+v, live chunks %d", d, chunks[d.ID])
		}
	}
	want := map[int]bool{2: true, 3: true}
	for _, n := range chunks {
		if !want[n] {
			t.Errorf("chunks %v, want 2 and 3", chunks)
		}
	}
}
