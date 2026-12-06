package proxy

import (
	"bytes"
	"math"
	"strings"
	"testing"
	"time"
)

// fakeClock is a settable clock for LiveDecode.
type fakeClock struct{ t time.Time }

func (c *fakeClock) now() time.Time      { return c.t }
func (c *fakeClock) add(d time.Duration) { c.t = c.t.Add(d) }
func newFakeClock() *fakeClock           { return &fakeClock{t: time.Date(2026, 12, 6, 12, 0, 0, 0, time.UTC)} }
func feed(c *LiveDecode, b []byte, split int) { // split ≤ 0: one write
	if split <= 0 {
		c.Write(b)
		return
	}
	for i := 0; i < len(b); i += split {
		c.Write(b[i:min(i+split, len(b))])
	}
}

func contentLine(s string) string {
	return `data: {"choices":[{"delta":{"content":"` + s + `"},"index":0}]}` + "\n\n"
}

// Fixtures are shaped on the streams recorded in Stage 24.1 (ninfer DSpark: compact JSON, the
// role chunk has content ""; Basalt: JSON with blanks, a tool-call answer).
func TestLiveDecodeRecordedStreams(t *testing.T) {
	for _, tc := range []struct {
		file       string
		chunks     int
		predicted  int
		serverTokS float64
	}{
		{"live-ninfer-dspark.sse", 5, 768, 106.05460924670089},
		{"live-basalt-tool.sse", 3, 43, 313.0},
	} {
		raw := fx(t, tc.file)
		crlf := bytes.ReplaceAll(raw, []byte("\n"), []byte("\r\n"))
		for _, v := range []struct {
			name  string
			b     []byte
			split int
		}{{"whole", raw, 0}, {"bytes", raw, 1}, {"7", raw, 7}, {"13", raw, 13}, {"crlf", crlf, 0}, {"crlf-bytes", crlf, 1}} {
			c := NewLiveDecode(newFakeClock().now, 0)
			feed(c, v.b, v.split)
			if c.Chunks() != tc.chunks || c.PredictedN != tc.predicted || c.ServerTokS != tc.serverTokS {
				t.Errorf("%s/%s: chunks %d predicted %d server %v, want %d %d %v", tc.file, v.name,
					c.Chunks(), c.PredictedN, c.ServerTokS, tc.chunks, tc.predicted, tc.serverTokS)
			}
			if got, ok := c.TokS(); !ok || got != tc.serverTokS {
				t.Errorf("%s/%s: TokS %v %v, want the server's %v", tc.file, v.name, got, ok, tc.serverTokS)
			}
		}
	}
}

func TestLiveDecodeRateAndRatio(t *testing.T) {
	for _, ratio := range []float64{1, 2.4} {
		clk := newFakeClock()
		c := NewLiveDecode(clk.now, ratio)
		if _, ok := c.TokS(); ok {
			t.Fatal("value before any chunk")
		}
		feed(c, []byte(contentLine("a")), 0)
		t0 := clk.t
		clk.add(50 * time.Millisecond)
		feed(c, []byte(contentLine("b")), 0)
		if _, ok := c.TokS(); ok {
			t.Errorf("ratio %v: value with 2 chunks over 50 ms", ratio)
		}
		clk.add(50 * time.Millisecond)
		feed(c, []byte(contentLine("c")), 0)
		want := 2 / 0.1 * ratio
		if got, ok := c.TokS(); !ok || math.Abs(got-want) > 1e-9 {
			t.Errorf("ratio %v: TokS %v %v, want %v", ratio, got, ok, want)
		}
		if c.First() != t0 || c.Last() != clk.t || c.Chunks() != 3 {
			t.Errorf("first %v last %v chunks %d", c.First(), c.Last(), c.Chunks())
		}
		// the final timings replace the estimate
		feed(c, []byte(`data: {"choices":[{"delta":{},"finish_reason":"stop"}],"timings":{"predicted_n":7,"predicted_per_second":123.5}}`+"\n\n"), 0)
		if got, _ := c.TokS(); got != 123.5 || c.PredictedN != 7 || c.Chunks() != 3 {
			t.Errorf("after timings: TokS %v predicted %d chunks %d", got, c.PredictedN, c.Chunks())
		}
	}
}

// Without a known ratio only chunks marked Single give an estimate; mixed chunks are weighted.
func TestLiveDecodeSingleAndUnknownRatio(t *testing.T) {
	run := func(ratio float64, single ...bool) *LiveDecode {
		clk := newFakeClock()
		c := NewLiveDecode(clk.now, ratio)
		for i, s := range single {
			if i > 0 {
				clk.add(100 * time.Millisecond)
			}
			c.Single = s
			feed(c, []byte(contentLine("x")), 0)
		}
		return c
	}
	if v, ok := run(0, false, false, false).TokS(); ok {
		t.Errorf("unknown ratio: estimate %v", v)
	}
	if v, ok := run(0, true, true, false).TokS(); ok {
		t.Errorf("unknown ratio, mixed chunks: estimate %v", v)
	}
	if v, ok := run(0, true, true, true).TokS(); !ok || math.Abs(v-10) > 1e-9 {
		t.Errorf("single chunks: %v %v, want 10", v, ok)
	}
	c := run(3, true, true, false, false) // 8 tokens in 4 chunks, 10 chunks/s
	if v, ok := c.TokS(); !ok || math.Abs(v-20) > 1e-9 {
		t.Errorf("mixed chunks: %v %v, want 20", v, ok)
	}
	feed(c, []byte(`data: {"choices":[],"timings":{"predicted_n":8,"predicted_per_second":21}}`+"\n\n"), 0)
	if n, tok := c.Scaled(); n != 2 || tok != 6 {
		t.Errorf("scaled %d chunks, %d tokens, want 2 and 6", n, tok)
	}
	c = run(0, false, false)
	feed(c, []byte(`data: {"choices":[],"timings":{"predicted_n":4,"predicted_per_second":21}}`+"\n\n"), 0)
	if v, ok := c.TokS(); !ok || v != 21 {
		t.Errorf("unknown ratio with timings: %v %v, want the server's 21", v, ok)
	}
}

// A chunk's time is when its line is complete, not when it started.
func TestLiveDecodeLineSplitAcrossWrites(t *testing.T) {
	clk := newFakeClock()
	c := NewLiveDecode(clk.now, 1)
	line := []byte(contentLine("x"))
	c.Write(line[:10])
	clk.add(time.Second)
	c.Write(line[10:])
	if c.Chunks() != 1 || c.First() != clk.t {
		t.Errorf("chunks %d first %v, want 1 at %v", c.Chunks(), c.First(), clk.t)
	}
}

func TestLiveDecodeIgnoredLines(t *testing.T) {
	s := strings.Join([]string{
		`: keep-alive comment`,
		`event: message`,
		`data: {"choices":[{"delta":{"role":"assistant"},"index":0}]}`,
		`data: {"choices":[{"delta":{"content":""},"index":0}]}`,
		`data: {"choices":[{"delta":{"reasoning_content":""},"index":0}]}`,
		`data: {"choices":[{"delta":{"tool_calls":[]},"index":0}]}`,
		`data: {"choices":[{"delta":{"tool_calls":null},"index":0}]}`,
		`data: {"choices":[{"delta":{},"index":0}]}`,
		`data: {"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":9}}`,
		`data: {"choices":[{"delta":{"content":"x"`, // cut off: not JSON
		`data: not json`,
		`data: [DONE]`,
		`data:`,
		`content: "x"`,
		``,
	}, "\n")
	c := NewLiveDecode(nil, 1)
	feed(c, []byte(s), 3)
	if c.Chunks() != 0 || c.PredictedN != 0 {
		t.Errorf("chunks %d predicted %d, want none", c.Chunks(), c.PredictedN)
	}
	if _, ok := c.TokS(); ok {
		t.Error("value without chunks")
	}
}

// Only one count per SSE chunk, also with several choices; "data:" without a blank works.
func TestLiveDecodeOneCountPerChunk(t *testing.T) {
	c := NewLiveDecode(nil, 1)
	feed(c, []byte(`data:{"choices":[{"delta":{"content":"a"},"index":0},{"delta":{"content":"b"},"index":1}]}`+"\n"), 0)
	if c.Chunks() != 1 {
		t.Errorf("chunks %d, want 1", c.Chunks())
	}
}

func TestLiveDecodeOverlongLineSkipped(t *testing.T) {
	c := NewLiveDecode(nil, 1)
	big := `data: {"choices":[{"delta":{"content":"` + strings.Repeat("x", maxLiveLine) + `"}}]}` + "\n"
	feed(c, []byte(big), 1<<16)
	feed(c, []byte(contentLine("ok")), 0)
	if c.Chunks() != 1 {
		t.Errorf("chunks %d, want 1 (the long line skipped, the next counted)", c.Chunks())
	}
	if len(c.line) != 0 {
		t.Errorf("line buffer kept %d bytes", len(c.line))
	}
}
