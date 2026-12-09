package proxy

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"reflect"
	"regexp"
	"strings"
	"sync"
	"testing"
	"time"

	"infer-hub/internal/testsrv"
)

func TestMain(m *testing.M) {
	testsrv.MaybeRun()
	os.Exit(m.Run())
}

type seenReq struct {
	method, uri string
	header      http.Header
	body        []byte
}

// upstream is a fake ninfer: records requests; handler(w, r, body, n) answers (n from 1).
type upstream struct {
	*httptest.Server
	mu   sync.Mutex
	seen []seenReq
}

func newUpstream(t *testing.T, h func(w http.ResponseWriter, r *http.Request, body []byte, n int)) *upstream {
	u := &upstream{}
	u.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		u.mu.Lock()
		u.seen = append(u.seen, seenReq{r.Method, r.RequestURI, r.Header.Clone(), body})
		n := len(u.seen)
		u.mu.Unlock()
		h(w, r, body, n)
	}))
	t.Cleanup(u.Close)
	return u
}

func (u *upstream) req(i int) seenReq {
	u.mu.Lock()
	defer u.mu.Unlock()
	return u.seen[i]
}

func (u *upstream) count() int {
	u.mu.Lock()
	defer u.mu.Unlock()
	return len(u.seen)
}

type events struct {
	mu  sync.Mutex
	all []Event
}

func (e *events) add(ev Event) { e.mu.Lock(); e.all = append(e.all, ev); e.mu.Unlock() }
func (e *events) of(typ string) []Event {
	e.mu.Lock()
	defer e.mu.Unlock()
	var out []Event
	for _, x := range e.all {
		if x.Type == typ {
			out = append(out, x)
		}
	}
	return out
}

// wait returns the events of typ once there are at least n (the proxy emits a tool failure when
// it reads the upstream EOF, which can come after the client already has the whole response).
func (e *events) wait(t *testing.T, typ string, n int) []Event {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for {
		if got := e.of(typ); len(got) >= n || time.Now().After(deadline) {
			return got
		}
		time.Sleep(5 * time.Millisecond)
	}
}

func newProxy(t *testing.T, upstreamURL string, mod func(*Options)) (*Proxy, string, *events) {
	t.Helper()
	ev := &events{}
	o := Options{Upstream: upstreamURL, Strict: Strict{Enabled: true}, OnEvent: ev.add}
	if mod != nil {
		mod(&o)
	}
	p, err := New(o)
	if err != nil {
		t.Fatal(err)
	}
	srv := httptest.NewServer(p)
	t.Cleanup(srv.Close)
	return p, srv.URL, ev
}

const toolsJSON = `[{"type":"function","function":{"name":"question","parameters":{"type":"object"}}},` +
	`{"type":"function","function":{"name":"bash","parameters":{"type":"object"}}},` +
	`{"type":"function","function":{"name":"read","strict":false,"parameters":{"type":"object"}}},` +
	`{"type":"custom","custom":{"name":"x"}}]`

func chatBody(extra string) string {
	return `{"model":"m","messages":[{"role":"user","content":"„ż” <b>&"}],"tools":` + toolsJSON + extra + `}`
}

func post(t *testing.T, url, body string, hdr ...string) *http.Response {
	t.Helper()
	req, _ := http.NewRequest("POST", url, strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	for i := 0; i+1 < len(hdr); i += 2 {
		req.Header.Set(hdr[i], hdr[i+1])
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	return resp
}

func readAll(t *testing.T, r *http.Response) []byte {
	t.Helper()
	defer r.Body.Close()
	b, err := io.ReadAll(r.Body)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func strictFlags(t *testing.T, body []byte) []any {
	t.Helper()
	var b struct {
		Tools []struct {
			Function map[string]any `json:"function"`
		} `json:"tools"`
	}
	if err := json.Unmarshal(body, &b); err != nil {
		t.Fatalf("%v: %s", err, body)
	}
	var out []any
	for _, tl := range b.Tools {
		if tl.Function == nil {
			out = append(out, "-")
		} else {
			out = append(out, tl.Function["strict"])
		}
	}
	return out
}

func okJSON(w http.ResponseWriter, content string) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]any{"choices": []any{map[string]any{"index": 0,
		"message": map[string]any{"content": content}, "finish_reason": "stop"}}})
}

func TestMarkStrict(t *testing.T) {
	raw := []byte(chatBody(`,"stream":true`))
	body, n, stream, tools, ok := MarkStrict(raw, Strict{Enabled: true})
	if !ok || n != 2 || !stream || tools != 4 {
		t.Fatalf("%d %v %d %v", n, stream, tools, ok)
	}
	if got := strictFlags(t, body); !reflect.DeepEqual(got, []any{true, true, false, "-"}) {
		t.Fatalf("flags %v", got)
	}
	if !bytes.Contains(body, []byte(`"content":"„ż” <b>&"`)) {
		t.Fatalf("other values changed: %s", body)
	}
	body, n, _, _, _ = MarkStrict(raw, Strict{Enabled: true, Only: []string{"bash"}})
	if n != 1 || !reflect.DeepEqual(strictFlags(t, body), []any{nil, true, false, "-"}) {
		t.Fatalf("only: %d %s", n, body)
	}
	// an explicit false is respected (OpenCode sends it; grammar sampling is slow)
	if body, n, _, _, _ = MarkStrict(raw, Strict{Enabled: true, Only: []string{"read"}}); body != nil || n != 0 {
		t.Fatalf("explicit false overridden: %d %s", n, body)
	}
	// already strict: true is left as sent
	done := []byte(`{"tools":[{"type":"function","function":{"name":"a","strict": true}}]}`)
	if body, n, _, _, ok := MarkStrict(done, Strict{Enabled: true}); body != nil || n != 0 || !ok {
		t.Fatalf("strict true re-marked: %d %s", n, body)
	}
	if body, n, _, tools, ok := MarkStrict(raw, Strict{}); body != nil || n != 0 || tools != 4 || !ok {
		t.Fatal("disabled")
	}
	if _, n, _, _, ok := MarkStrict([]byte(`{"messages":[]}`), Strict{Enabled: true}); n != 0 || !ok {
		t.Fatal("no tools")
	}
	for _, bad := range []string{"{not json", "[1]", "null"} {
		if _, _, _, _, ok := MarkStrict([]byte(bad), Strict{Enabled: true}); ok {
			t.Errorf("%q accepted", bad)
		}
	}
	// big integers survive (no float64 round trip)
	body, _, _, _, _ = MarkStrict([]byte(`{"seed":12345678901234567890,"tools":`+toolsJSON+`}`), Strict{Enabled: true})
	if !bytes.Contains(body, []byte(`"seed":12345678901234567890`)) {
		t.Fatalf("number changed: %s", body)
	}
}

func TestChatToolsMarkedStrict(t *testing.T) {
	up := newUpstream(t, func(w http.ResponseWriter, r *http.Request, b []byte, n int) { okJSON(w, "hi") })
	p, base, ev := newProxy(t, up.URL, nil)
	resp := post(t, base+"/v1/chat/completions?x=1", chatBody(""), "Accept-Encoding", "gzip")
	if resp.StatusCode != 200 || !strings.Contains(string(readAll(t, resp)), `"content":"hi"`) {
		t.Fatal(resp.Status)
	}
	s := up.req(0)
	if s.uri != "/v1/chat/completions?x=1" || s.header.Get("Accept-Encoding") != "" {
		t.Fatalf("%+v", s)
	}
	if got := strictFlags(t, s.body); !reflect.DeepEqual(got, []any{true, true, false, "-"}) {
		t.Fatalf("flags %v", got)
	}
	if s.header.Get("Content-Length") != fmt.Sprint(len(s.body)) {
		t.Fatalf("content-length %q vs %d", s.header.Get("Content-Length"), len(s.body))
	}
	want := Stats{Requests: 1, ChatRequests: 1, StrictMarked: 2}
	if p.Stats() != want {
		t.Fatalf("%+v", p.Stats())
	}
	cr := ev.of(EventChatRequest)
	if len(cr) != 1 || cr[0].StrictMarked != 2 || cr[0].Tools != 4 || cr[0].ID != 1 {
		t.Fatalf("%+v", cr)
	}
}

func TestStrictDisabledAndNameList(t *testing.T) {
	up := newUpstream(t, func(w http.ResponseWriter, r *http.Request, b []byte, n int) { okJSON(w, "hi") })
	p, base, _ := newProxy(t, up.URL, func(o *Options) { o.Strict = Strict{} })
	raw := chatBody("")
	readAll(t, post(t, base+"/v1/chat/completions", raw))
	if string(up.req(0).body) != raw {
		t.Fatal("body not forwarded byte for byte")
	}
	p.SetStrict(Strict{Enabled: true, Only: []string{"bash"}})
	readAll(t, post(t, base+"/v1/chat/completions", raw))
	if got := strictFlags(t, up.req(1).body); !reflect.DeepEqual(got, []any{nil, true, false, "-"}) {
		t.Fatalf("%v", got)
	}
}

func TestNoStrictHeader(t *testing.T) {
	up := newUpstream(t, func(w http.ResponseWriter, r *http.Request, b []byte, n int) { okJSON(w, "hi") })
	p, base, ev := newProxy(t, up.URL, nil)
	raw := chatBody("")
	readAll(t, post(t, base+"/v1/chat/completions", raw, NoStrictHeader, "1"))
	s := up.req(0)
	if string(s.body) != raw {
		t.Fatalf("body changed: %s", s.body)
	}
	if s.header.Get(NoStrictHeader) != "" {
		t.Fatal("header forwarded upstream")
	}
	if p.Stats().StrictMarked != 0 {
		t.Fatalf("%+v", p.Stats())
	}
	if cr := ev.of(EventChatRequest); len(cr) != 1 || cr[0].StrictMarked != 0 || cr[0].Tools != 4 {
		t.Fatalf("%+v", cr)
	}
}

func TestPassthrough(t *testing.T) {
	up := newUpstream(t, func(w http.ResponseWriter, r *http.Request, b []byte, n int) {
		w.Header().Set("Content-Type", "text/plain")
		w.Header().Set("X-Up", "1")
		w.WriteHeader(201)
		fmt.Fprintf(w, "%s %s %d", r.Method, r.RequestURI, len(b))
	})
	_, base, ev := newProxy(t, up.URL, nil)
	resp, err := http.Get(base + "/v1/models")
	if err != nil {
		t.Fatal(err)
	}
	if b := readAll(t, resp); resp.StatusCode != 201 || resp.Header.Get("X-Up") != "1" || string(b) != "GET /v1/models 0" {
		t.Fatalf("%d %s", resp.StatusCode, b)
	}
	responses := `{"model":"m","input":"x","tools":` + toolsJSON + `}`
	readAll(t, post(t, base+"/v1/responses", responses))
	if string(up.req(1).body) != responses {
		t.Fatal("responses API rewritten")
	}
	readAll(t, post(t, base+"/v1/chat/completions", "{not json"))
	if string(up.req(2).body) != "{not json" {
		t.Fatal("unparsable body changed")
	}
	if len(ev.of(EventChatRequest)) != 0 {
		t.Fatal("chat-request event for unparsable body")
	}
}

// chunked writes buf in pieces with a flush after each.
func chunked(w http.ResponseWriter, ct string, buf []byte, size int) {
	w.Header().Set("Content-Type", ct)
	fl := w.(http.Flusher)
	for i := 0; i < len(buf); i += size {
		w.Write(buf[i:min(i+size, len(buf))])
		fl.Flush()
	}
}

func TestSSEByteIdentical(t *testing.T) {
	sse := fx(t, "resp-toolcall-stream.sse")
	up := newUpstream(t, func(w http.ResponseWriter, r *http.Request, b []byte, n int) {
		chunked(w, "text/event-stream", sse, 997)
	})
	p, base, _ := newProxy(t, up.URL, nil)
	resp := post(t, base+"/v1/chat/completions", chatBody(`,"stream":true`))
	if b := readAll(t, resp); !bytes.Equal(b, sse) || resp.Header.Get("Content-Type") != "text/event-stream" {
		t.Fatal("stream changed")
	}
	if p.Stats().ToolFailures != 0 {
		t.Fatal("false tool failure")
	}
}

func TestSSEFlushedPerChunk(t *testing.T) {
	release := make(chan struct{})
	up := newUpstream(t, func(w http.ResponseWriter, r *http.Request, b []byte, n int) {
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, "data: {}\n\n")
		w.(http.Flusher).Flush()
		<-release
	})
	_, base, _ := newProxy(t, up.URL, nil)
	resp := post(t, base+"/v1/chat/completions", `{"stream":true}`)
	defer resp.Body.Close()
	defer close(release)
	got := make(chan string, 1)
	go func() {
		buf := make([]byte, 64)
		n, _ := resp.Body.Read(buf)
		got <- string(buf[:n])
	}()
	select {
	case s := <-got:
		if s != "data: {}\n\n" {
			t.Fatalf("%q", s)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("first chunk not flushed")
	}
}

const strict400 = `{"error":{"message":"strict tool arguments: unsupported keyword uniqueItems"}}`

func TestStrict400Retried(t *testing.T) {
	up := newUpstream(t, func(w http.ResponseWriter, r *http.Request, b []byte, n int) {
		if n == 1 {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(400)
			io.WriteString(w, strict400)
			return
		}
		okJSON(w, "hi")
	})
	p, base, ev := newProxy(t, up.URL, nil)
	raw := chatBody("")
	resp := post(t, base+"/v1/chat/completions", raw)
	if b := readAll(t, resp); resp.StatusCode != 200 || !strings.Contains(string(b), "hi") {
		t.Fatalf("%d %s", resp.StatusCode, b)
	}
	if up.count() != 2 || strictFlags(t, up.req(0).body)[0] != true || string(up.req(1).body) != raw {
		t.Fatal("retry did not send the original body")
	}
	if up.req(1).header.Get("Content-Length") != fmt.Sprint(len(raw)) {
		t.Fatal("retry content-length")
	}
	sr := ev.of(EventStrictRetry)
	if p.Stats().StrictRetries != 1 || len(sr) != 1 || !strings.Contains(sr[0].Message, "uniqueItems") {
		t.Fatalf("%+v %+v", p.Stats(), sr)
	}
}

func TestStrict400RetriedOnlyOnce(t *testing.T) {
	up := newUpstream(t, func(w http.ResponseWriter, r *http.Request, b []byte, n int) {
		w.WriteHeader(400)
		io.WriteString(w, strict400)
	})
	_, base, _ := newProxy(t, up.URL, nil)
	resp := post(t, base+"/v1/chat/completions", chatBody(""))
	if b := readAll(t, resp); resp.StatusCode != 400 || string(b) != strict400 || up.count() != 2 {
		t.Fatalf("%d %s %d", resp.StatusCode, b, up.count())
	}
}

func TestOther400NotRetried(t *testing.T) {
	big := `{"error":{"message":"bad messages"},"pad":"` + strings.Repeat("x", 100<<10) + `"}`
	up := newUpstream(t, func(w http.ResponseWriter, r *http.Request, b []byte, n int) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(400)
		io.WriteString(w, big)
	})
	_, base, _ := newProxy(t, up.URL, nil)
	resp := post(t, base+"/v1/chat/completions", chatBody(""))
	if b := readAll(t, resp); resp.StatusCode != 400 || string(b) != big || up.count() != 1 {
		t.Fatalf("%d len %d count %d", resp.StatusCode, len(b), up.count())
	}
	// a 400 mentioning strict without our marking is not retried
	strictUp := newUpstream(t, func(w http.ResponseWriter, r *http.Request, b []byte, n int) {
		w.WriteHeader(400)
		io.WriteString(w, strict400)
	})
	_, base2, _ := newProxy(t, strictUp.URL, nil)
	readAll(t, post(t, base2+"/v1/chat/completions", `{"messages":[]}`))
	if strictUp.count() != 1 {
		t.Fatal("retried without marking")
	}
}

func TestUpstreamDown502(t *testing.T) {
	p, base, ev := newProxy(t, "http://127.0.0.1:1", nil)
	for _, path := range []string{"/v1/models", "/v1/chat/completions"} {
		resp := post(t, base+path, chatBody(""))
		b := readAll(t, resp)
		var e struct {
			Error struct{ Message, Type string }
		}
		json.Unmarshal(b, &e)
		if resp.StatusCode != 502 || !strings.Contains(e.Error.Message, "inference server unavailable") || e.Error.Type != "upstream_error" {
			t.Fatalf("%s: %d %s", path, resp.StatusCode, b)
		}
	}
	if p.Stats().UpstreamErrors != 2 || len(ev.of(EventUpstreamError)) != 2 {
		t.Fatalf("%+v", p.Stats())
	}
}

func TestClientAbortCancelsUpstream(t *testing.T) {
	closed := make(chan struct{})
	up := newUpstream(t, func(w http.ResponseWriter, r *http.Request, b []byte, n int) {
		w.Header().Set("Content-Type", "text/event-stream")
		tick := time.NewTicker(20 * time.Millisecond)
		defer tick.Stop()
		for {
			io.WriteString(w, "data: {}\n\n")
			w.(http.Flusher).Flush()
			select {
			case <-r.Context().Done():
				close(closed)
				return
			case <-tick.C:
			}
		}
	})
	p, base, _ := newProxy(t, up.URL, nil)
	ctx, cancel := context.WithCancel(context.Background())
	req, _ := http.NewRequestWithContext(ctx, "POST", base+"/v1/chat/completions", strings.NewReader(`{"stream":true}`))
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Read(make([]byte, 16))
	cancel()
	select {
	case <-closed:
	case <-time.After(3 * time.Second):
		t.Fatal("upstream not aborted")
	}
	if p.Stats().UpstreamErrors != 0 {
		t.Fatal("client abort counted as upstream error")
	}
}

func TestBodyTooLarge(t *testing.T) {
	up := newUpstream(t, func(w http.ResponseWriter, r *http.Request, b []byte, n int) { okJSON(w, "hi") })
	_, base, _ := newProxy(t, up.URL, nil)
	resp := post(t, base+"/v1/chat/completions", strings.Repeat("x", maxBody+1))
	if readAll(t, resp); resp.StatusCode != 413 || up.count() != 0 {
		t.Fatalf("%d %d", resp.StatusCode, up.count())
	}
}

func TestSetUpstream(t *testing.T) {
	p, err := New(Options{Upstream: "http://127.0.0.1:8081"})
	if err != nil {
		t.Fatal(err)
	}
	for _, bad := range []string{"", "127.0.0.1:8081", "https://x", "http://"} {
		if p.SetUpstream(bad) == nil {
			t.Errorf("%q accepted", bad)
		}
	}
	up := newUpstream(t, func(w http.ResponseWriter, r *http.Request, b []byte, n int) { okJSON(w, "moved") })
	srv := httptest.NewServer(p)
	defer srv.Close()
	if err := p.SetUpstream(up.URL); err != nil {
		t.Fatal(err)
	}
	if b := readAll(t, post(t, srv.URL+"/v1/chat/completions", "{}")); !strings.Contains(string(b), "moved") {
		t.Fatalf("%s", b)
	}
}

// --- 4.2 markup detection and capture ---

var markupContent = Marker + `{"name":"bash","args":{"command":"echo "hi""}}<|end_message|>`

func TestToolFailureJSON(t *testing.T) {
	var resp []byte
	up := newUpstream(t, func(w http.ResponseWriter, r *http.Request, b []byte, n int) {
		resp, _ = json.Marshal(map[string]any{"choices": []any{map[string]any{"index": 0,
			"message": map[string]any{"content": markupContent}, "finish_reason": "stop"}}})
		w.Header().Set("Content-Type", "application/json")
		w.Write(resp)
	})
	p, base, ev := newProxy(t, up.URL, nil)
	before := time.Now()
	got := readAll(t, post(t, base+"/v1/chat/completions?a=1", chatBody("")))
	if !bytes.Equal(got, resp) {
		t.Fatal("response modified")
	}
	f := ev.wait(t, EventToolFailure, 1)
	if len(f) != 1 || p.Stats().ToolFailures != 1 {
		t.Fatalf("%+v", f)
	}
	c := f[0].Failure
	if c.URL != "/v1/chat/completions?a=1" || c.StrictMarked != 2 || c.StrictRetry || c.Replay || c.Status != 200 ||
		!strings.Contains(c.ContentType, "json") || !bytes.Equal(c.Response, resp) || c.ResponseBytes != int64(len(resp)) ||
		c.ResponseTruncated || !strings.HasPrefix(c.Snippet, Marker) || c.StartedAt.Before(before) || c.EndedAt.Before(c.StartedAt) {
		t.Fatalf("%+v", c)
	}
	if got := strictFlags(t, c.SentBody); !reflect.DeepEqual(got, []any{true, true, false, "-"}) {
		t.Fatalf("sent body flags %v", got)
	}
}

func TestToolFailureSSESplit(t *testing.T) {
	sse := sseOf("Let me run it. <|content_invo", `ke_tool_json|>{"name":"bash",`, `"args":{}}<|end_message|>`)
	up := newUpstream(t, func(w http.ResponseWriter, r *http.Request, b []byte, n int) {
		chunked(w, "text/event-stream", sse, 17)
	})
	_, base, ev := newProxy(t, up.URL, nil)
	if got := readAll(t, post(t, base+"/v1/chat/completions", chatBody(`,"stream":true`))); !bytes.Equal(got, sse) {
		t.Fatal("stream changed")
	}
	f := ev.wait(t, EventToolFailure, 1)
	if len(f) != 1 || !bytes.Equal(f[0].Failure.Response, sse) || !strings.Contains(f[0].Failure.ContentType, "event-stream") {
		t.Fatalf("%+v", f)
	}
}

func TestReplayFlagged(t *testing.T) {
	up := newUpstream(t, func(w http.ResponseWriter, r *http.Request, b []byte, n int) { okJSON(w, markupContent) })
	_, base, ev := newProxy(t, up.URL, nil)
	readAll(t, post(t, base+"/v1/chat/completions", chatBody(""), ReplayHeader, "1"))
	f := ev.wait(t, EventToolFailure, 1)
	if len(f) != 1 || !f[0].Failure.Replay {
		t.Fatalf("%+v", f)
	}
	if up.req(0).header.Get(ReplayHeader) != "" {
		t.Fatal("replay header forwarded")
	}
}

func TestToolFailureAfterStrictRetry(t *testing.T) {
	up := newUpstream(t, func(w http.ResponseWriter, r *http.Request, b []byte, n int) {
		if n == 1 {
			w.WriteHeader(400)
			io.WriteString(w, strict400)
			return
		}
		okJSON(w, markupContent)
	})
	_, base, ev := newProxy(t, up.URL, nil)
	raw := chatBody("")
	readAll(t, post(t, base+"/v1/chat/completions", raw))
	f := ev.wait(t, EventToolFailure, 1)
	if len(f) != 1 || !f[0].Failure.StrictRetry || string(f[0].Failure.SentBody) != raw ||
		!strings.Contains(f[0].Failure.StrictError, "uniqueItems") {
		t.Fatalf("%+v", f)
	}
}

func TestNoFailureOnSuccessAndCaptureCap(t *testing.T) {
	up := newUpstream(t, func(w http.ResponseWriter, r *http.Request, b []byte, n int) { okJSON(w, "fine") })
	_, base, ev := newProxy(t, up.URL, nil)
	readAll(t, post(t, base+"/v1/chat/completions", chatBody("")))
	if len(ev.of(EventToolFailure)) != 0 {
		t.Fatal("failure on success")
	}
	var big []byte
	up2 := newUpstream(t, func(w http.ResponseWriter, r *http.Request, b []byte, n int) {
		big, _ = json.Marshal(map[string]any{"choices": []any{map[string]any{"message": map[string]any{"content": markupContent + strings.Repeat("x", 5000)}}}})
		w.Header().Set("Content-Type", "application/json")
		w.Write(big)
	})
	_, base2, ev2 := newProxy(t, up2.URL, func(o *Options) { o.MaxCapture = 1000 })
	readAll(t, post(t, base2+"/v1/chat/completions", chatBody("")))
	f := ev2.wait(t, EventToolFailure, 1)
	if len(f) != 1 || len(f[0].Failure.Response) != 1000 || f[0].Failure.ResponseBytes != int64(len(big)) || !f[0].Failure.ResponseTruncated {
		t.Fatalf("%+v", f)
	}
}

func TestEventHandlerPanicIgnored(t *testing.T) {
	up := newUpstream(t, func(w http.ResponseWriter, r *http.Request, b []byte, n int) { okJSON(w, markupContent) })
	_, base, _ := newProxy(t, up.URL, func(o *Options) { o.OnEvent = func(Event) { panic("listener") } })
	resp := post(t, base+"/v1/chat/completions", chatBody(""))
	if b := readAll(t, resp); resp.StatusCode != 200 || !strings.Contains(string(b), "end_message") {
		t.Fatalf("%d %s", resp.StatusCode, b)
	}
}

// End to end against the fake ninfer-serve: markup answers in JSON and SSE are detected.
func TestFakeServerMarkup(t *testing.T) {
	port := testsrv.FreePort(t)
	srv := testsrv.Start(t, []string{"--port", fmt.Sprint(port)}, "FAKE_CHAT=markup", "FAKE_DELAY_MS=0")
	if !srv.WaitFor(regexp.MustCompile(`listening on`), 10*time.Second) {
		t.Fatalf("fake not ready:\n%s", srv.Output())
	}
	p, base, ev := newProxy(t, fmt.Sprintf("http://127.0.0.1:%d", port), nil)
	readAll(t, post(t, base+"/v1/chat/completions", chatBody("")))
	readAll(t, post(t, base+"/v1/chat/completions", chatBody(`,"stream":true`)))
	f := ev.wait(t, EventToolFailure, 2)
	if len(f) != 2 || p.Stats().ToolFailures != 2 || !strings.Contains(f[1].Failure.ContentType, "event-stream") {
		t.Fatalf("%+v", f)
	}
	for _, x := range f {
		if x.Failure.Snippet != testsrv.Markup {
			t.Errorf("snippet %q", x.Failure.Snippet)
		}
	}
}
