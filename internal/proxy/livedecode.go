package proxy

import (
	"bytes"
	"encoding/json"
	"time"
)

// Live decode speed of a streamed chat response (Stage 24, SPEC §5.3).
//
// LiveDecode is fed the raw SSE bytes of one response in any split. A chunk counts when any
// choices[].delta has non-empty content, reasoning_content or tool_calls. Without a drafter (and
// on Basalt) one chunk is one token; ninfer with a drafter sends one chunk per verify step (~2
// tokens), so the caller passes a tokens-per-chunk ratio. Chunks received while Single is set
// are one token each whatever the ratio (DSpark with several decoding requests). The last chunk of ninfer and Basalt
// carries `timings` (predicted_n, predicted_per_second): from then on the exact server figure
// is reported. Not safe for concurrent use.

const (
	liveMinChunks = 2
	liveMinSpan   = 100 * time.Millisecond
	maxLiveLine   = 4 << 20 // a longer SSE line is skipped
)

// LiveDecode counts content chunks of one SSE response.
type LiveDecode struct {
	now   func() time.Time
	ratio float64 // 0 = not known

	// Single marks the chunks of the following writes as one token each.
	Single bool

	line     []byte
	skipping bool // dropping the rest of an over-long line

	chunks      int
	single      int // of chunks: counted while Single was set
	first, last time.Time

	// From the stream's `timings` object (0 when it had none yet).
	PredictedN int
	ServerTokS float64
}

// NewLiveDecode returns a counter using now as its clock (nil = time.Now) and ratio tokens per
// chunk (≤ 0 = not known: no estimate from chunks that need it).
func NewLiveDecode(now func() time.Time, ratio float64) *LiveDecode {
	if now == nil {
		now = time.Now
	}
	return &LiveDecode{now: now, ratio: max(ratio, 0)}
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
			if c.Single {
				c.single++
			}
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

// Scaled returns the chunks that carry ratio tokens and, once the stream sent `timings`, the
// output tokens in them.
func (c *LiveDecode) Scaled() (chunks, tokens int) {
	return c.chunks - c.single, max(c.PredictedN-c.single, 0)
}

// First and Last return the times of the first and last content chunk (zero before any).
func (c *LiveDecode) First() time.Time { return c.first }
func (c *LiveDecode) Last() time.Time  { return c.last }

// TokS returns the decode speed: the server's figure once the stream sent `timings`, else
// (chunks − 1) / (last − first) × mean tokens per chunk; ok is false before 2 chunks spanning
// 100 ms and when the ratio is needed but not known.
func (c *LiveDecode) TokS() (tokS float64, ok bool) {
	if c.ServerTokS > 0 {
		return c.ServerTokS, true
	}
	span := c.last.Sub(c.first)
	if c.chunks < liveMinChunks || span < liveMinSpan {
		return 0, false
	}
	scaled := c.chunks - c.single
	if scaled > 0 && c.ratio == 0 {
		return 0, false
	}
	perChunk := (float64(scaled)*c.ratio + float64(c.single)) / float64(c.chunks)
	return float64(c.chunks-1) / span.Seconds() * perChunk, true
}
