package proxy

import (
	"bytes"
	"encoding/json"
	"slices"
	"time"
)

// Live decode speed of a streamed chat response (Stage 24, SPEC §5.3).
//
// LiveDecode is fed the raw SSE bytes of one response in any split. A chunk counts when any
// choices[].delta has non-empty content, reasoning_content or tool_calls. Without a drafter (and
// on Basalt) one chunk is one token, so chunks over time are the speed. ninfer with a drafter puts
// any number of tokens in a chunk (a whole tool call in a few), so there the proxy asks for
// `timings` (predicted_n, predicted_per_second) on every chunk (addTimings) and nothing is
// estimated. The last chunk of ninfer and Basalt always carries them: the exact server figure
// wins once there is one. Not safe for concurrent use.

const (
	liveMinChunks   = 2
	liveMinSpan     = 100 * time.Millisecond
	liveTimingsSpan = time.Second
	maxLiveLine     = 4 << 20 // a longer SSE line is skipped
)

// LiveDecode counts content chunks of one SSE response.
type LiveDecode struct {
	now      func() time.Time
	estimate bool // one chunk is one token

	line     []byte
	skipping bool // dropping the rest of an over-long line

	chunks      int
	first, last time.Time

	// From the stream's `timings` object (0 when it had none yet).
	PredictedN int
	ServerTokS float64
}

// NewLiveDecode returns a counter using now as its clock (nil = time.Now); estimate = one chunk is
// one token, so there is a value without `timings`.
func NewLiveDecode(now func() time.Time, estimate bool) *LiveDecode {
	if now == nil {
		now = time.Now
	}
	return &LiveDecode{now: now, estimate: estimate}
}

// Write feeds response bytes; it never fails.
func (c *LiveDecode) Write(p []byte) (int, error) {
	n := len(p)
	for len(p) > 0 {
		i := bytes.IndexByte(p, '\n')
		if i < 0 {
			c.add(p)
			break
		}
		c.add(p[:i])
		if !c.skipping {
			c.handle(bytes.TrimSuffix(c.line, []byte{'\r'}))
		}
		c.line, c.skipping = c.line[:0], false
		p = p[i+1:]
	}
	return n, nil
}

func (c *LiveDecode) add(b []byte) {
	if c.skipping {
		return
	}
	if len(c.line)+len(b) > maxLiveLine {
		c.line, c.skipping = c.line[:0], true
		return
	}
	c.line = append(c.line, b...)
}

type liveChunk struct {
	Choices []struct {
		Delta struct {
			Content   string          `json:"content"`
			Reasoning string          `json:"reasoning_content"`
			ToolCalls json.RawMessage `json:"tool_calls"`
		} `json:"delta"`
	} `json:"choices"`
	Timings *struct {
		PredictedN         float64 `json:"predicted_n"`
		PredictedPerSecond float64 `json:"predicted_per_second"`
	} `json:"timings"`
}

func (c *LiveDecode) handle(line []byte) {
	data, ok := bytes.CutPrefix(line, []byte("data:"))
	if !ok {
		return
	}
	data = bytes.TrimSpace(data)
	if len(data) == 0 || data[0] != '{' {
		return // [DONE] and the like
	}
	var ch liveChunk
	if json.Unmarshal(data, &ch) != nil {
		return
	}
	if t := ch.Timings; t != nil {
		c.PredictedN, c.ServerTokS = int(t.PredictedN), t.PredictedPerSecond
	}
	for _, x := range ch.Choices {
		d := x.Delta
		if d.Content != "" || d.Reasoning != "" || hasToolCalls(d.ToolCalls) {
			now := c.now()
			if c.chunks == 0 {
				c.first = now
			}
			c.last = now
			c.chunks++
			return
		}
	}
}

// hasToolCalls is true for a non-empty JSON array.
func hasToolCalls(raw json.RawMessage) bool {
	var l []json.RawMessage
	return len(raw) > 0 && json.Unmarshal(raw, &l) == nil && len(l) > 0
}

// Chunks returns the content chunks counted so far.
func (c *LiveDecode) Chunks() int { return c.chunks }

// First and Last return the times of the first and last content chunk (zero before any).
func (c *LiveDecode) First() time.Time { return c.first }
func (c *LiveDecode) Last() time.Time  { return c.last }

// TokS returns the decode speed: the server's figure once the stream sent `timings`, else, when one
// chunk is one token, (chunks − 1) / (last − first); ok is false when there is neither, and before
// 2 chunks spanning 100 ms.
func (c *LiveDecode) TokS() (tokS float64, ok bool) {
	if c.ServerTokS > 0 {
		return c.ServerTokS, true
	}
	span := c.last.Sub(c.first)
	if !c.estimate || c.chunks < liveMinChunks || span < liveMinSpan {
		return 0, false
	}
	return float64(c.chunks-1) / span.Seconds(), true
}

// Running is TokS for a stream that still runs: the server's figure too waits for liveTimingsSpan
// of chunks, because it counts the whole first drafted round over almost no time.
func (c *LiveDecode) Running() (tokS float64, ok bool) {
	if c.ServerTokS > 0 && c.last.Sub(c.first) < liveTimingsSpan {
		return 0, false
	}
	return c.TokS()
}

// addTimings asks the server for `timings` on every chunk of a streamed chat request; the rest of
// the body stays as sent. A client's own timings_per_token is respected.
func addTimings(raw []byte) []byte {
	var top map[string]json.RawMessage
	var stream bool
	if json.Unmarshal(raw, &top) != nil || json.Unmarshal(top["stream"], &stream) != nil || !stream {
		return raw
	}
	if _, has := top["timings_per_token"]; has {
		return raw
	}
	i := bytes.IndexByte(raw, '{') + 1
	return slices.Concat(raw[:i], []byte(`"timings_per_token":true,`), raw[i:])
}
