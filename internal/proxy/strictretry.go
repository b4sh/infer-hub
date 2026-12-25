package proxy

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"sync"
)

// maxToolRetries limits how often one request is sent again without one more tool's strict.
const maxToolRetries = 16

// toolKey identifies a tool by its whole `function` object as the client sent it (name, schema).
type toolKey [sha256.Size]byte

func keyOf(function []byte) toolKey { return sha256.Sum256(function) }

// rejectedTools are the tools a server run refused as strict; later requests leave them unmarked.
type rejectedTools struct {
	mu sync.RWMutex
	m  map[toolKey]bool
}

func newRejectedTools() *rejectedTools { return &rejectedTools{m: map[toolKey]bool{}} }

func (r *rejectedTools) has(k toolKey) bool {
	r.mu.RLock()
	defer r.mu.RUnlock()
	return r.m[k]
}

// add reports whether k is new.
func (r *rejectedTools) add(k toolKey) bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.m[k] {
		return false
	}
	r.m[k] = true
	return true
}

// use makes m the marking of the next attempt; strictMarked counts only what stayed marked.
func (p *Proxy) use(st *chatState, m marking) {
	p.strictMarked.Add(int64(len(m.marked) - st.strictMarked))
	st.marking, st.strictMarked, st.sent = m, len(m.marked), st.raw
	if m.body != nil {
		st.sent = m.body
	}
}

// roundTripper sends a request again after a 400 about strict: without the strict of the tool the
// error names, for each such tool; without any when it names none (or too many).
type roundTripper struct{ p *Proxy }

func (rt roundTripper) RoundTrip(req *http.Request) (*http.Response, error) {
	p := rt.p
	st, _ := req.Context().Value(ctxKey{}).(*chatState)
	for {
		resp, err := p.transport.RoundTrip(req)
		if err != nil || st == nil || st.strictMarked == 0 || resp.StatusCode != http.StatusBadRequest {
			return resp, err
		}
		head, rerr := io.ReadAll(io.LimitReader(resp.Body, maxStrictErrBody))
		if rerr != nil {
			resp.Body.Close()
			return nil, rerr
		}
		if !p.unmark(st, head) {
			resp.Body = readCloser{io.MultiReader(bytes.NewReader(head), resp.Body), resp.Body}
			return resp, nil
		}
		resp.Body.Close()
		req = req.Clone(req.Context())
		setBody(req, st.sent)
	}
}

// unmark prepares the next attempt after a 400 with the body head; false = the answer is for the
// client.
func (p *Proxy) unmark(st *chatState, head []byte) bool {
	if !strings.Contains(strings.ToLower(string(head)), "strict") {
		return false
	}
	msg := errorMessage(head)
	tool, own := namedTool(msg, st.marking)
	if own {
		return false // the client asked for strict itself
	}
	st.retry, st.strictError = true, truncRunes(string(head), 2000)
	p.strictRetries.Add(1)
	if tool == "" || st.tries >= maxToolRetries {
		p.use(st, marking{})
		p.emit(Event{Type: EventStrictRetry, ID: st.id, Message: truncRunes(string(head), 500)})
		return true
	}
	st.tries++
	isNew := false
	for _, t := range st.marking.marked {
		if t.name == tool && st.rejected.add(t.key) {
			isNew = true
		}
	}
	m, _ := markStrict(st.raw, st.cfg, st.rejected.has)
	p.use(st, m)
	if isNew { // else a parallel request reported it
		_, reason, _ := strings.Cut(msg, toolPrefix(tool))
		p.emit(Event{Type: EventStrictRetry, ID: st.id, Tool: tool, Message: truncRunes(reason, 500)})
	}
	return true
}

// errorMessage is the error.message of an OpenAI-style error body, else the whole body.
func errorMessage(body []byte) string {
	var b struct {
		Error struct {
			Message string `json:"message"`
		} `json:"error"`
	}
	if json.Unmarshal(body, &b) == nil && b.Error.Message != "" {
		return b.Error.Message
	}
	return string(body)
}

// toolPrefix is how ninfer names the refused tool: `strict tool <name>: <reason>`.
func toolPrefix(name string) string { return "strict tool " + name + ": " }

// namedTool is the tool of the request the message names ("" = none); own = one the client marked
// strict itself. The longest name wins: a name may contain ": ".
func namedTool(msg string, m marking) (name string, own bool) {
	found := func(n string) bool {
		return n != "" && len(n) > len(name) && strings.HasPrefix(msg, toolPrefix(n))
	}
	for _, t := range m.marked {
		if found(t.name) {
			name = t.name
		}
	}
	for _, n := range m.own {
		if found(n) {
			name, own = n, true
		}
	}
	return name, own
}
