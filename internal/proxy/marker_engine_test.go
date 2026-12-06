package proxy

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"infer-hub/internal/testsrv"
)

// Stage 21.2: the scanners look for the engine's marker; empty = Marker.
func TestScannerForMarker(t *testing.T) {
	const m = "<tool_call>"
	for _, ct := range []string{"application/json", "text/event-stream", ""} {
		var body []byte
		switch ct {
		case "application/json":
			body = []byte(`{"choices":[{"message":{"content":"x <tool_call><function=f>"}}]}`)
		case "text/event-stream":
			body = []byte("data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"x <tool_call>y\"}}]}\n\n")
		default:
			body = []byte("x <tool_call>y")
		}
		s := NewScannerFor(ct, m)
		s.Write(body)
		if found, snip := s.End(); !found || snip[:len(m)] != m {
			t.Errorf("%q: found=%v snip=%q", ct, found, snip)
		}
		d := NewScannerFor(ct, "")
		d.Write(body)
		if found, _ := d.End(); found {
			t.Errorf("%q: default marker matched %q", ct, body)
		}
	}
	p, err := New(Options{Upstream: "http://127.0.0.1:1"})
	if err != nil {
		t.Fatal(err)
	}
	if p.markerCfg() != "" {
		t.Fatal("default marker not empty")
	}
	p.SetMarker(m)
	if p.markerCfg() != m {
		t.Fatal("SetMarker")
	}
}

// Stage 21.8: through the proxy with Basalt's marker, unparsed `<tool_call>` content is a tool
// failure in JSON and SSE (the marker split across chunks); ninfer's marker does not see it.
// Strict marking follows the setting the same way for both engines.
func TestBasaltMarkupThroughProxy(t *testing.T) {
	var gotBody atomic.Value
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		gotBody.Store(string(raw))
		if strings.Contains(string(raw), `"stream":true`) {
			w.Header().Set("Content-Type", "text/event-stream")
			for _, part := range []string{testsrv.BasaltMarkup[:6], testsrv.BasaltMarkup[6:]} {
				b, _ := json.Marshal(map[string]any{"choices": []any{map[string]any{"index": 0, "delta": map[string]any{"content": part}}}})
				fmt.Fprintf(w, "data: %s\n\n", b)
			}
			fmt.Fprint(w, "data: [DONE]\n\n")
			return
		}
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(map[string]any{"choices": []any{map[string]any{"index": 0,
			"message": map[string]any{"role": "assistant", "content": testsrv.BasaltMarkup}}}})
	}))
	defer up.Close()
	for _, c := range []struct {
		marker string
		strict bool
		found  bool
	}{
		{BasaltMarker, true, true},
		{BasaltMarker, false, true},
		{Marker, true, false},
	} {
		for _, stream := range []bool{false, true} {
			var mu sync.Mutex
			var fails []*Capture
			p, err := New(Options{Upstream: up.URL, Strict: Strict{Enabled: c.strict}, OnEvent: func(e Event) {
				if e.Type == EventToolFailure {
					mu.Lock()
					fails = append(fails, e.Failure)
					mu.Unlock()
				}
			}})
			if err != nil {
				t.Fatal(err)
			}
			p.SetMarker(c.marker)
			srv := httptest.NewServer(p)
			body := fmt.Sprintf(`{"stream":%v,"messages":[],"tools":[{"type":"function","function":{"name":"shell","parameters":{}}}]}`, stream)
			resp, err := http.Post(srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(body))
			if err != nil {
				t.Fatal(err)
			}
			io.ReadAll(resp.Body)
			resp.Body.Close()
			srv.Close()
			mu.Lock()
			n := len(fails)
			ok := n == 0 || strings.HasPrefix(fails[0].Snippet, "<tool_call><function=shell>")
			mu.Unlock()
			if (n == 1) != c.found || !ok {
				t.Errorf("marker %q stream %v: %d failures", c.marker, stream, n)
			}
			if sent := gotBody.Load().(string); strings.Contains(sent, `"strict":true`) != c.strict {
				t.Errorf("strict %v: sent %s", c.strict, sent)
			}
		}
	}
}
