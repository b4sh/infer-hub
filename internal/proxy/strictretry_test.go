package proxy

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"sync"
	"testing"
)

type fakeTool struct {
	name   string
	bad    bool
	strict string // "" = not sent
}

func toolsBody(tools ...fakeTool) string {
	var l []string
	for _, tl := range tools {
		strict, kw := "", "minLength"
		if tl.strict != "" {
			strict = `"strict":` + tl.strict + `,`
		}
		if tl.bad {
			kw = "BAD"
		}
		l = append(l, fmt.Sprintf(`{"type":"function","function":{"name":%q,%s"parameters":{"type":"object","%s":1}}}`, tl.name, strict, kw))
	}
	return `{"stream":false,"messages":[],"tools":[` + strings.Join(l, ",") + `]}`
}

// strictServer refuses the first strict tool whose schema has BAD, like ninfer (§8, Stage 43.1).
func strictServer(t *testing.T) *upstream {
	return newUpstream(t, func(w http.ResponseWriter, r *http.Request, b []byte, n int) {
		var body struct {
			Tools []struct {
				Function struct {
					Name       string
					Strict     bool
					Parameters json.RawMessage
				}
			}
		}
		json.Unmarshal(b, &body)
		for _, tl := range body.Tools {
			if tl.Function.Strict && strings.Contains(string(tl.Function.Parameters), "BAD") {
				w.WriteHeader(400)
				json.NewEncoder(w).Encode(map[string]any{"error": map[string]any{"code": "invalid_prompt",
					"message": "strict tool " + tl.Function.Name + ": unsupported JSON schema keyword: BAD"}})
				return
			}
		}
		if r.Header.Get("X-Stream") != "" {
			w.Header().Set("Content-Type", "text/event-stream")
			io.WriteString(w, "data: {\"choices\":[]}\n\ndata: [DONE]\n\n")
			return
		}
		okJSON(w, "hi")
	})
}

func eventTools(ev *events) (out []string) {
	for _, e := range ev.of(EventStrictRetry) {
		out = append(out, e.Tool+"|"+e.Message)
	}
	return out
}

func TestStrictDroppedPerTool(t *testing.T) {
	const reason = "|unsupported JSON schema keyword: BAD"
	for _, c := range []struct {
		name   string
		tools  []fakeTool
		status int
		tries  int
		flags  []any // of the last attempt
		events []string
		stats  int64 // strictMarked
	}{
		{"one bad", []fakeTool{{"a", false, ""}, {"b", true, ""}, {"c", false, ""}}, 200, 2, []any{true, nil, true}, []string{"b" + reason}, 2},
		{"three bad", []fakeTool{{"a", true, ""}, {"b", true, ""}, {"ok", false, ""}, {"c", true, ""}}, 200, 4, []any{nil, nil, true, nil},
			[]string{"a" + reason, "b" + reason, "c" + reason}, 1},
		{"only a bad one", []fakeTool{{"a", true, ""}}, 200, 2, []any{nil}, []string{"a" + reason}, 0},
		{"names with : and /", []fakeTool{{"x: y", true, ""}, {"x", false, ""}, {"p/q:r", true, ""}}, 200, 3, []any{nil, true, nil},
			[]string{"x: y" + reason, "p/q:r" + reason}, 1},
		{"client's own strict", []fakeTool{{"a", false, ""}, {"mine", true, "true"}}, 400, 1, []any{true, true}, nil, 1},
		{"strict false is kept", []fakeTool{{"a", true, "false"}, {"b", true, ""}, {"c", false, ""}}, 200, 2, []any{false, nil, true}, []string{"b" + reason}, 1},
	} {
		up := strictServer(t)
		p, base, ev := newProxy(t, up.URL, nil)
		resp := post(t, base+"/v1/chat/completions", toolsBody(c.tools...))
		b := readAll(t, resp)
		if resp.StatusCode != c.status || up.count() != c.tries {
			t.Errorf("%s: status %d (%s), %d tries", c.name, resp.StatusCode, b, up.count())
			continue
		}
		if got := strictFlags(t, up.req(up.count()-1).body); !reflect.DeepEqual(got, c.flags) {
			t.Errorf("%s: strict %v, want %v", c.name, got, c.flags)
		}
		if got := eventTools(ev); !reflect.DeepEqual(got, c.events) {
			t.Errorf("%s: events %q, want %q", c.name, got, c.events)
		}
		if s := p.Stats(); s.StrictMarked != c.stats || s.StrictRetries != int64(c.tries-1) {
			t.Errorf("%s: %+v", c.name, s)
		}
	}
}

// Past the limit the original goes out; the next request goes on from the remembered tools.
func TestStrictRetryLimit(t *testing.T) {
	up := strictServer(t)
	p, base, ev := newProxy(t, up.URL, nil)
	tools := []fakeTool{{"good", false, ""}}
	for i := range maxToolRetries + 2 {
		tools = append(tools, fakeTool{fmt.Sprintf("bad%d", i), true, ""})
	}
	raw := toolsBody(tools...)
	resp := post(t, base+"/v1/chat/completions", raw)
	readAll(t, resp)
	if resp.StatusCode != 200 || up.count() != maxToolRetries+2 || string(up.req(maxToolRetries+1).body) != raw {
		t.Fatalf("%d, %d tries", resp.StatusCode, up.count())
	}
	if e := ev.of(EventStrictRetry); len(e) != maxToolRetries+1 || e[maxToolRetries].Tool != "" || p.Stats().StrictMarked != 0 {
		t.Fatalf("%d events, %+v", len(e), p.Stats())
	}
	readAll(t, post(t, base+"/v1/chat/completions", raw))
	if up.count() != maxToolRetries+2+3 || strictFlags(t, up.req(up.count()-1).body)[0] != true {
		t.Fatalf("second request: %d tries in all", up.count())
	}
}

func TestRejectedToolsRemembered(t *testing.T) {
	up := strictServer(t)
	p, base, ev := newProxy(t, up.URL, nil)
	send := func(body string) int {
		t.Helper()
		before := up.count()
		resp := post(t, base+"/v1/chat/completions", body, "X-Stream", "1")
		if b := readAll(t, resp); resp.StatusCode != 200 || !strings.Contains(string(b), "[DONE]") {
			t.Fatalf("%d %s", resp.StatusCode, b)
		}
		return up.count() - before
	}
	a, b := fakeTool{"a", false, ""}, fakeTool{"b", true, ""}
	if n := send(toolsBody(a, b)); n != 2 {
		t.Fatalf("first: %d tries", n)
	}
	if n := send(toolsBody(b, a)); n != 1 || !reflect.DeepEqual(strictFlags(t, up.req(2).body), []any{nil, true}) {
		t.Fatalf("second: %d tries", n)
	}
	// another schema under the same name is tried again
	fixed := toolsBody(a, fakeTool{"b", false, ""})
	if n := send(fixed); n != 1 || !reflect.DeepEqual(strictFlags(t, up.req(3).body), []any{true, true}) {
		t.Fatalf("changed schema: %d tries", n)
	}
	if n := len(ev.of(EventStrictRetry)); n != 1 {
		t.Fatalf("%d events", n)
	}
	// a server start (SetStrict) forgets; the name list still applies
	p.SetStrict(Strict{Enabled: true, Only: []string{"b"}})
	if n := send(toolsBody(a, b)); n != 2 || !reflect.DeepEqual(strictFlags(t, up.req(up.count()-1).body), []any{nil, nil}) {
		t.Fatalf("after a start: %d tries", n)
	}
	if n := len(ev.of(EventStrictRetry)); n != 2 {
		t.Fatalf("%d events after a start", n)
	}
}

func TestStrictRetryParallel(t *testing.T) {
	up := strictServer(t)
	p, base, ev := newProxy(t, up.URL, nil)
	body := toolsBody(fakeTool{"a", false, ""}, fakeTool{"b", true, ""}, fakeTool{"c", true, ""})
	var wg sync.WaitGroup
	for range 12 {
		wg.Go(func() {
			resp, err := http.Post(base+"/v1/chat/completions", "application/json", strings.NewReader(body))
			if err != nil {
				t.Error(err)
				return
			}
			defer resp.Body.Close()
			if resp.StatusCode != 200 {
				t.Errorf("status %d", resp.StatusCode)
			}
		})
	}
	wg.Wait()
	if n := len(ev.of(EventStrictRetry)); n != 2 || p.Stats().StrictMarked != 12 {
		t.Fatalf("%d events, %+v", n, p.Stats())
	}
}

// The client leaves while the first attempt runs: no second one.
func TestStrictRetryClientGone(t *testing.T) {
	entered, release := make(chan struct{}), make(chan struct{})
	up := newUpstream(t, func(w http.ResponseWriter, r *http.Request, b []byte, n int) {
		close(entered)
		<-release
		w.WriteHeader(400)
		io.WriteString(w, `{"error":{"message":"strict tool a: no"}}`)
	})
	done := make(chan struct{})
	p, _, _ := newProxy(t, up.URL, nil)
	req, _ := http.NewRequest("POST", "http://x/v1/chat/completions", strings.NewReader(toolsBody(fakeTool{"a", true, ""})))
	ctx, cancel := context.WithCancel(context.Background())
	go func() { defer close(done); p.ServeHTTP(httptest.NewRecorder(), req.WithContext(ctx)) }()
	<-entered
	cancel()
	<-done
	close(release)
	if up.count() != 1 || p.Stats().StrictRetries != 0 || p.Stats().UpstreamErrors != 0 {
		t.Fatalf("%d tries, %+v", up.count(), p.Stats())
	}
}
