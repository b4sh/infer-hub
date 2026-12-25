// Package proxy is the strict-tools proxy in front of ninfer-serve (OpenAI-compatible).
//
//   - POST …/chat/completions: function tools without a `strict` field are marked `strict: true`
//     (grammar-constrained arguments; needs structured-output). An explicit `false` (OpenCode
//     sends it on every tool) is respected: grammar sampling roughly halves the generation speed.
//     A request with NoStrictHeader is not marked. On an HTTP 400 about strict the request is sent
//     again (strictretry.go).
//   - Everything else is passed through unchanged; responses are flushed per chunk (SSE).
//   - Chat responses are scanned for raw tool markup. The body sent upstream and the response
//     (up to MaxCapture bytes) are kept while the request runs; on markup a tool-failure event
//     carries them, otherwise they are dropped.
//   - Streamed chat responses feed a live decode counter (livedecode.go); its value goes out as
//     decode-live events while the response runs and once at its end.
package proxy

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"log"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// ReplayHeader marks requests sent by the replay tool; their failures are flagged as replays.
const ReplayHeader = "X-Infer-Hub-Replay"

// NoStrictHeader turns strict marking off for one request (replay --no-strict).
const NoStrictHeader = "X-Infer-Hub-No-Strict"

const (
	maxBody           = 64 << 20 // chat request body
	defaultMaxCapture = 8 << 20  // response bytes kept for a failure record
	maxStrictErrBody  = 64 << 10 // 400 body read to look for "strict"
)

// Event types.
const (
	EventChatRequest   = "chat-request"
	EventStrictRetry   = "strict-retry"
	EventToolFailure   = "tool-failure"
	EventUpstreamError = "upstream-error"
	EventToolCalls     = "tool-calls" // a chat response with tool calls (ToolCalls > 0)
	// EventDecodeLive: live decode speed of a streamed chat response (Stage 24): at most one per
	// LiveInterval while it runs (once there is a value) and one with Done at its end.
	EventDecodeLive = "decode-live"
)

// DefaultLiveInterval is the minimum time between two decode-live events of one request.
const DefaultLiveInterval = 500 * time.Millisecond

// Tokens per chunk learnt from a finished stream (ninfer DSpark sends ~2 per chunk, Stage 24.1).
const (
	liveRatioMinTokens = 64 // shorter answers (tool calls) send many tokens in a few chunks
	liveRatioMax       = 8
)

// LiveMode says how many tokens a content chunk of the running server carries.
type LiveMode int

const (
	LiveExact     LiveMode = iota // one token: Basalt, ninfer without a drafter
	LiveLearn                     // a ratio learnt from finished streams; no estimate before that
	LiveLearnSolo                 // LiveLearn, but one token while several streams decode (DSpark)
)

// Event is emitted synchronously to Options.OnEvent; the handler must not block for long.
type Event struct {
	Type         string    `json:"type"`
	At           time.Time `json:"at"`
	ID           uint64    `json:"id"` // request number in this proxy
	Stream       bool      `json:"stream,omitempty"`
	Tools        int       `json:"tools,omitempty"`
	StrictMarked int       `json:"strictMarked,omitempty"`
	ToolCalls    int       `json:"toolCalls,omitempty"` // tool-calls: parsed calls in the response
	Message      string    `json:"message,omitempty"`   // strict-retry: upstream error text; upstream-error: cause
	Tool         string    `json:"tool,omitempty"`      // strict-retry: the only tool that lost strict ("" = all)
	Failure      *Capture  `json:"failure,omitempty"`   // tool-failure
	// decode-live: content chunks so far, tok/s (estimate while running; the server's figure in
	// the final event when the stream sent timings, 0 when there is no value), end of stream.
	Chunks int     `json:"chunks,omitempty"`
	TokS   float64 `json:"tokS,omitempty"`
	Done   bool    `json:"done,omitempty"`
}

// Capture is what a tool-failure record is built from.
type Capture struct {
	StartedAt         time.Time `json:"startedAt"`
	EndedAt           time.Time `json:"endedAt"`
	URL               string    `json:"url"`
	SentBody          []byte    `json:"sentBody"` // the body of the attempt that produced the response
	Status            int       `json:"status"`
	ContentType       string    `json:"contentType"`
	Response          []byte    `json:"response"`
	ResponseBytes     int64     `json:"responseBytes"`
	ResponseTruncated bool      `json:"responseTruncated"`
	Snippet           string    `json:"snippet"`
	StrictMarked      int       `json:"strictMarked"`
	StrictRetry       bool      `json:"strictRetry"`
	StrictError       string    `json:"strictError,omitempty"`
	Replay            bool      `json:"replay"`
}

// Strict selects which function tools get `strict: true`.
type Strict struct {
	Enabled bool     `json:"enabled"`
	Only    []string `json:"only"` // empty = all
}

// Stats are counters since the proxy was created.
type Stats struct {
	Requests       int64 `json:"requests"`
	ChatRequests   int64 `json:"chatRequests"`
	StrictMarked   int64 `json:"strictMarked"`
	StrictRetries  int64 `json:"strictRetries"`
	ToolFailures   int64 `json:"toolFailures"`
	ToolCalls      int64 `json:"toolCalls"` // parsed tool calls in chat responses
	UpstreamErrors int64 `json:"upstreamErrors"`
}

// Options configure New.
type Options struct {
	Upstream   string // e.g. http://127.0.0.1:8081
	Strict     Strict
	OnEvent    func(Event)
	MaxCapture int // default 8 MiB
	// LiveInterval spaces decode-live events (default DefaultLiveInterval); Now is the clock of
	// the live counters (default time.Now).
	LiveInterval time.Duration
	Now          func() time.Time
}

// Proxy is an http.Handler.
type Proxy struct {
	mu         sync.RWMutex
	upstream   *url.URL
	strict     Strict
	rejected   *rejectedTools // tools the running server refused as strict (Stage 43)
	marker     string         // tool markup the scanners look for ("" = Marker)
	onEvent    func(Event)
	maxCapture int
	transport  *http.Transport
	rp         *httputil.ReverseProxy
	nextID     atomic.Uint64

	liveInterval time.Duration
	now          func() time.Time
	// newTicker returns a tick channel and its stop func (tests drive the ticks).
	newTicker    func(time.Duration) (<-chan time.Time, func())
	liveTicked   func()   // test hook: called after each tick was handled
	liveMode     LiveMode // under mu, as the next two
	liveRatio    float64  // tokens per chunk; 0 = not known yet
	liveDecoding int      // streams between their first content chunk and their end

	requests, chatRequests, strictMarked, strictRetries, toolFailures, toolCalls, upstreamErrors atomic.Int64
}

// New creates a proxy. Upstream must be an http URL.
func New(o Options) (*Proxy, error) {
	p := &Proxy{strict: o.Strict, rejected: newRejectedTools(), onEvent: o.OnEvent, maxCapture: o.MaxCapture,
		liveInterval: o.LiveInterval, now: o.Now, newTicker: realTicker, liveRatio: 1}
	if p.maxCapture <= 0 {
		p.maxCapture = defaultMaxCapture
	}
	if p.liveInterval <= 0 {
		p.liveInterval = DefaultLiveInterval
	}
	if p.now == nil {
		p.now = time.Now
	}
	if err := p.SetUpstream(o.Upstream); err != nil {
		return nil, err
	}
	p.transport = &http.Transport{
		Proxy:               nil, // never an environment proxy for 127.0.0.1
		DialContext:         (&net.Dialer{Timeout: 5 * time.Second}).DialContext,
		MaxIdleConnsPerHost: 16,
		IdleConnTimeout:     90 * time.Second,
		DisableCompression:  true,
	}
	p.rp = &httputil.ReverseProxy{
		Rewrite: func(pr *httputil.ProxyRequest) {
			pr.SetURL(p.Upstream())
			pr.Out.Header.Del(ReplayHeader)
		},
		Transport:      roundTripper{p},
		FlushInterval:  -1,
		ModifyResponse: p.modifyResponse,
		ErrorHandler:   p.errorHandler,
		ErrorLog:       log.New(io.Discard, "", 0),
	}
	return p, nil
}

// SetUpstream changes the upstream base URL.
func (p *Proxy) SetUpstream(raw string) error {
	u, err := url.Parse(raw)
	if err != nil || u.Scheme != "http" || u.Host == "" {
		return errors.New("upstream must be an http://host:port URL")
	}
	p.mu.Lock()
	p.upstream = u
	p.mu.Unlock()
	return nil
}

// Upstream returns the upstream base URL.
func (p *Proxy) Upstream() *url.URL {
	p.mu.RLock()
	defer p.mu.RUnlock()
	return p.upstream
}

// SetMarker sets the tool markup to look for (the running engine's; "" = Marker).
func (p *Proxy) SetMarker(m string) {
	p.mu.Lock()
	p.marker = m
	p.mu.Unlock()
}

func (p *Proxy) markerCfg() string {
	p.mu.RLock()
	defer p.mu.RUnlock()
	return p.marker
}

// SetLiveMode sets the mode of new live counters and forgets the tokens per chunk learnt so far
// (called at each server start: the engine or its drafter may differ).
func (p *Proxy) SetLiveMode(m LiveMode) {
	p.mu.Lock()
	p.liveMode, p.liveRatio = m, 0
	if m == LiveExact {
		p.liveRatio = 1
	}
	p.mu.Unlock()
}

// LiveMode returns the mode set by SetLiveMode.
func (p *Proxy) LiveMode() LiveMode {
	p.mu.RLock()
	defer p.mu.RUnlock()
	return p.liveMode
}

// LiveRatio returns the tokens per chunk new live counters use (0 = not known yet).
func (p *Proxy) LiveRatio() float64 {
	p.mu.RLock()
	defer p.mu.RUnlock()
	return p.liveRatio
}

func realTicker(d time.Duration) (<-chan time.Time, func()) {
	t := time.NewTicker(d)
	return t.C, t.Stop
}

// SetStrict changes strict marking for later requests and forgets the tools refused so far (called
// at each server start: another engine or version may take them).
func (p *Proxy) SetStrict(s Strict) {
	p.mu.Lock()
	p.strict = Strict{Enabled: s.Enabled, Only: append([]string(nil), s.Only...)}
	p.rejected = newRejectedTools()
	p.mu.Unlock()
}

func (p *Proxy) strictCfg() (Strict, *rejectedTools) {
	p.mu.RLock()
	defer p.mu.RUnlock()
	return p.strict, p.rejected
}

// Stats returns the counters.
func (p *Proxy) Stats() Stats {
	return Stats{
		Requests: p.requests.Load(), ChatRequests: p.chatRequests.Load(), StrictMarked: p.strictMarked.Load(),
		StrictRetries: p.strictRetries.Load(), ToolFailures: p.toolFailures.Load(), ToolCalls: p.toolCalls.Load(), UpstreamErrors: p.upstreamErrors.Load(),
	}
}

func (p *Proxy) emit(e Event) {
	if p.onEvent == nil {
		return
	}
	e.At = time.Now()
	defer func() { recover() }() // a listener must not break the proxy
	p.onEvent(e)
}

// chatState follows one chat request through retry, response and scan.
type chatState struct {
	id           uint64
	startedAt    time.Time
	url          string
	raw          []byte // body as received
	sent         []byte // body of the current attempt
	cfg          Strict
	rejected     *rejectedTools // those of the server run the request started in
	marking      marking        // tools of the current attempt
	strictMarked int            // tools the proxy marked in the current attempt
	retry        bool           // sent again after a 400 about strict
	tries        int            // attempts sent again without one tool's strict
	strictError  string
	replay       bool
}

type ctxKey struct{}

func isChat(r *http.Request) bool {
	return r.Method == http.MethodPost && strings.HasSuffix(r.URL.Path, "/chat/completions")
}

func (p *Proxy) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	id := p.nextID.Add(1)
	p.requests.Add(1)
	if !isChat(r) {
		p.rp.ServeHTTP(w, r)
		return
	}
	p.chatRequests.Add(1)
	raw, err := io.ReadAll(io.LimitReader(r.Body, maxBody+1))
	if err != nil {
		return // client went away
	}
	if len(raw) > maxBody {
		writeJSONError(w, http.StatusRequestEntityTooLarge, "request body too large", "invalid_request_error")
		return
	}
	st := &chatState{id: id, startedAt: time.Now(), url: r.URL.RequestURI(), raw: raw, sent: raw,
		replay: r.Header.Get(ReplayHeader) != ""}
	cfg, rejected := p.strictCfg()
	if r.Header.Get(NoStrictHeader) != "" {
		cfg = Strict{}
	}
	r.Header.Del(NoStrictHeader)
	st.cfg, st.rejected = cfg, rejected
	if m, ok := markStrict(raw, cfg, rejected.has); ok {
		p.emit(Event{Type: EventChatRequest, ID: id, Stream: m.stream, Tools: m.tools, StrictMarked: len(m.marked)})
		p.use(st, m)
	}
	r = r.WithContext(context.WithValue(r.Context(), ctxKey{}, st))
	setBody(r, st.sent)
	r.Header.Del("Accept-Encoding") // keep the response scannable
	p.rp.ServeHTTP(w, r)
}

func setBody(r *http.Request, b []byte) {
	r.Body = io.NopCloser(bytes.NewReader(b))
	r.ContentLength = int64(len(b))
	r.TransferEncoding = nil
	r.GetBody = func() (io.ReadCloser, error) { return io.NopCloser(bytes.NewReader(b)), nil }
}

// MarkStrict sets `strict: true` on function tools without a strict field (all, or those named
// in s.Only). Only the tools are re-encoded; other top-level values are kept as sent. ok is
// false when the body is not a JSON object; body is nil when nothing was marked.
func MarkStrict(raw []byte, s Strict) (body []byte, marked int, stream bool, tools int, ok bool) {
	m, ok := markStrict(raw, s, nil)
	return m.body, len(m.marked), m.stream, m.tools, ok
}

// marking is the result of markStrict.
type marking struct {
	body   []byte // nil when nothing was marked
	stream bool
	tools  int
	marked []markedTool
	own    []string // tools the client itself sent with strict: true
}

type markedTool struct {
	name string
	key  toolKey
}

// markStrict is MarkStrict without the tools for which skip (may be nil) is true.
func markStrict(raw []byte, s Strict, skip func(toolKey) bool) (m marking, ok bool) {
	var top map[string]json.RawMessage
	if json.Unmarshal(raw, &top) != nil || top == nil {
		return m, false
	}
	json.Unmarshal(top["stream"], &m.stream)
	var list []json.RawMessage
	if json.Unmarshal(top["tools"], &list) != nil {
		return m, true
	}
	m.tools = len(list)
	if !s.Enabled {
		return m, true
	}
	for i, t := range list {
		var tool map[string]json.RawMessage
		if json.Unmarshal(t, &tool) != nil {
			continue
		}
		var typ string
		if json.Unmarshal(tool["type"], &typ) != nil || typ != "function" {
			continue
		}
		var fn map[string]json.RawMessage
		if json.Unmarshal(tool["function"], &fn) != nil || fn == nil {
			continue
		}
		var name string
		json.Unmarshal(fn["name"], &name)
		if v, has := fn["strict"]; has {
			if string(v) == "true" {
				m.own = append(m.own, name)
			}
			continue
		}
		if len(s.Only) > 0 && !contains(s.Only, name) {
			continue
		}
		key := keyOf(tool["function"])
		if skip != nil && skip(key) {
			continue
		}
		fn["strict"] = json.RawMessage("true")
		tool["function"] = mustEncode(fn)
		list[i] = mustEncode(tool)
		m.marked = append(m.marked, markedTool{name, key})
	}
	if len(m.marked) > 0 {
		top["tools"] = mustEncode(list)
		m.body = mustEncode(top)
	}
	return m, true
}

func contains(list []string, s string) bool {
	for _, x := range list {
		if x == s {
			return true
		}
	}
	return false
}

// mustEncode encodes without HTML escaping; the values come from valid JSON, so it cannot fail.
func mustEncode(v any) json.RawMessage {
	var b bytes.Buffer
	enc := json.NewEncoder(&b)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		panic(err)
	}
	return bytes.TrimRight(b.Bytes(), "\n")
}

type readCloser struct {
	io.Reader
	io.Closer
}

func (p *Proxy) modifyResponse(resp *http.Response) error {
	st, _ := resp.Request.Context().Value(ctxKey{}).(*chatState)
	if st == nil || resp.StatusCode != http.StatusOK {
		return nil
	}
	ct := resp.Header.Get("Content-Type")
	b := &scanBody{ReadCloser: resp.Body, p: p, st: st, status: resp.StatusCode,
		contentType: ct, scanner: NewScannerFor(ct, p.markerCfg())}
	if strings.Contains(strings.ToLower(ct), "event-stream") {
		b.live = p.startLive(st.id)
		b.calls = &sseToolCounter{}
	}
	resp.Body = b
	return nil
}

// liveState is the decode-live counter of one streamed response and its ticker goroutine.
type liveState struct {
	p    *Proxy
	id   uint64
	mode LiveMode
	mu   sync.Mutex
	c    *LiveDecode
	// decoding: counted in p.liveDecoding
	decoding bool
	stop     chan struct{}
	wg       sync.WaitGroup
	once     sync.Once
}

func (p *Proxy) startLive(id uint64) *liveState {
	l := &liveState{p: p, id: id, mode: p.LiveMode(), c: NewLiveDecode(p.now, p.LiveRatio()), stop: make(chan struct{})}
	tick, stopTick := p.newTicker(p.liveInterval)
	l.wg.Add(1)
	go func() {
		defer l.wg.Done()
		defer stopTick()
		for {
			select {
			case <-l.stop:
				return
			case <-tick:
				l.mu.Lock()
				n := l.c.Chunks()
				v, ok := l.c.TokS()
				l.mu.Unlock()
				if ok {
					p.emit(Event{Type: EventDecodeLive, ID: id, Chunks: n, TokS: v})
				}
				if p.liveTicked != nil {
					p.liveTicked()
				}
			}
		}
	}()
	return l
}

func (l *liveState) write(b []byte) {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.mode == LiveLearnSolo {
		l.p.mu.RLock()
		others := l.p.liveDecoding
		l.p.mu.RUnlock()
		if l.decoding {
			others--
		}
		l.c.Single = others > 0
	}
	l.c.Write(b)
	if !l.decoding && l.c.Chunks() > 0 {
		l.decoding = true
		l.p.mu.Lock()
		l.p.liveDecoding++
		l.p.mu.Unlock()
	}
}

// end stops the ticker, learns the tokens per chunk from a long stream with timings and emits
// the final event; only the first call does anything (EOF, read error, Close).
func (l *liveState) end() {
	l.once.Do(func() {
		close(l.stop)
		l.wg.Wait()
		l.mu.Lock()
		c := l.c
		n := c.Chunks()
		v, _ := c.TokS()
		scaled, tokens := c.Scaled()
		decoding := l.decoding
		l.mu.Unlock()
		l.p.mu.Lock()
		if decoding {
			l.p.liveDecoding--
		}
		if l.mode != LiveExact && l.mode == l.p.liveMode && tokens >= liveRatioMinTokens && scaled > 0 {
			l.p.liveRatio = min(max(float64(tokens)/float64(scaled), 1), liveRatioMax)
		}
		l.p.mu.Unlock()
		l.p.emit(Event{Type: EventDecodeLive, ID: l.id, Chunks: n, TokS: v, Done: true})
	})
}

// scanBody scans and captures the response as it is read; reports on EOF.
type scanBody struct {
	io.ReadCloser
	p           *Proxy
	st          *chatState
	status      int
	contentType string
	scanner     Scanner
	live        *liveState      // streamed responses only
	calls       *sseToolCounter // streamed responses only: counts past the capture limit
	kept        []byte
	total       int64
	done        bool
}

func (b *scanBody) Read(buf []byte) (int, error) {
	n, err := b.ReadCloser.Read(buf)
	if n > 0 {
		chunk := buf[:n]
		b.scanner.Write(chunk)
		if b.calls != nil {
			b.calls.Write(chunk)
		}
		if b.live != nil {
			b.live.write(chunk)
		}
		b.total += int64(n)
		if room := b.p.maxCapture - len(b.kept); room > 0 {
			b.kept = append(b.kept, chunk[:min(n, room)]...)
		}
	}
	if err == io.EOF && !b.done {
		b.done = true
		b.finish()
	}
	if err != nil && b.live != nil {
		b.live.end() // EOF, upstream error or cancel
	}
	return n, err
}

// Close ends the live counter too (the client went away before the upstream ended).
func (b *scanBody) Close() error {
	if b.live != nil {
		b.live.end()
	}
	return b.ReadCloser.Close()
}

func (b *scanBody) finish() {
	p, st := b.p, b.st
	var n int
	if b.calls != nil {
		n = b.calls.End()
	} else {
		n = CountToolCalls(b.kept, b.contentType)
	}
	if n > 0 {
		p.toolCalls.Add(int64(n))
		p.emit(Event{Type: EventToolCalls, ID: st.id, ToolCalls: n})
	}
	found, snippet := b.scanner.End()
	if !found {
		return
	}
	p.toolFailures.Add(1)
	p.emit(Event{Type: EventToolFailure, ID: st.id, Failure: &Capture{
		StartedAt: st.startedAt, EndedAt: time.Now(), URL: st.url, SentBody: st.sent,
		Status: b.status, ContentType: b.contentType, Response: b.kept, ResponseBytes: b.total,
		ResponseTruncated: b.total > int64(len(b.kept)), Snippet: snippet,
		StrictMarked: st.strictMarked, StrictRetry: st.retry, StrictError: st.strictError, Replay: st.replay,
	}})
}

func (p *Proxy) errorHandler(w http.ResponseWriter, r *http.Request, err error) {
	if r.Context().Err() != nil {
		return // the client went away; nothing to answer
	}
	p.upstreamErrors.Add(1)
	id := uint64(0)
	if st, ok := r.Context().Value(ctxKey{}).(*chatState); ok {
		id = st.id
	}
	p.emit(Event{Type: EventUpstreamError, ID: id, Message: err.Error()})
	writeJSONError(w, http.StatusBadGateway, "inference server unavailable: "+err.Error(), "upstream_error")
}

func writeJSONError(w http.ResponseWriter, status int, msg, typ string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(map[string]any{"error": map[string]any{"message": msg, "type": typ}})
}

// CountToolCalls counts the parsed tool calls of choice 0 in a chat response (JSON, or SSE
// where each call's first delta carries its name). A body that does not parse counts 0.
func CountToolCalls(body []byte, contentType string) int {
	if strings.Contains(strings.ToLower(contentType), "event-stream") {
		var c sseToolCounter
		c.Write(body)
		return c.End()
	}
	var resp struct {
		Choices []struct {
			Message struct {
				ToolCalls []json.RawMessage `json:"tool_calls"`
			} `json:"message"`
		} `json:"choices"`
	}
	if json.Unmarshal(body, &resp) != nil || len(resp.Choices) == 0 {
		return 0
	}
	return len(resp.Choices[0].Message.ToolCalls)
}

// maxSSELine bounds the partial line sseToolCounter keeps; a longer line is not counted.
const maxSSELine = 1 << 20

// sseToolCounter counts the tool calls of choice 0 in an SSE stream as it is read, so a stream
// longer than the capture is counted whole.
type sseToolCounter struct {
	line []byte
	long bool // the current line passed maxSSELine
	n    int
}

func (c *sseToolCounter) Write(p []byte) {
	for len(p) > 0 {
		i := bytes.IndexByte(p, '\n')
		part := p
		if i >= 0 {
			part = p[:i]
		}
		if !c.long {
			if len(c.line)+len(part) > maxSSELine {
				c.long, c.line = true, c.line[:0]
			} else {
				c.line = append(c.line, part...)
			}
		}
		if i < 0 {
			return
		}
		if !c.long {
			c.n += sseLineToolCalls(c.line)
		}
		c.line, c.long = c.line[:0], false
		p = p[i+1:]
	}
}

// End counts a last line without a newline and returns the total.
func (c *sseToolCounter) End() int {
	if !c.long && len(c.line) > 0 {
		c.n += sseLineToolCalls(c.line)
	}
	c.line, c.long = c.line[:0], false
	return c.n
}

// sseLineToolCalls counts the named tool-call deltas of choice 0 in one SSE line (each call's
// first delta carries its name).
func sseLineToolCalls(line []byte) int {
	line = bytes.TrimSpace(line)
	if !bytes.HasPrefix(line, []byte("data:")) || !bytes.Contains(line, []byte(`"tool_calls"`)) {
		return 0
	}
	var chunk struct {
		Choices []struct {
			Index int `json:"index"`
			Delta struct {
				ToolCalls []struct {
					Function struct {
						Name string `json:"name"`
					} `json:"function"`
				} `json:"tool_calls"`
			} `json:"delta"`
		} `json:"choices"`
	}
	if json.Unmarshal(bytes.TrimSpace(line[5:]), &chunk) != nil {
		return 0
	}
	n := 0
	for _, ch := range chunk.Choices {
		if ch.Index != 0 {
			continue
		}
		for _, tc := range ch.Delta.ToolCalls {
			if tc.Function.Name != "" {
				n++
			}
		}
	}
	return n
}
