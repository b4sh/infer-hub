package proxy

import (
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"infer-hub/internal/testsrv"
)

// Stage 21.11: CountToolCalls reads choice 0's parsed tool calls from JSON and SSE.
func TestCountToolCalls(t *testing.T) {
	for _, c := range []struct {
		ct, body string
		want     int
	}{
		{"application/json", `{"choices":[{"message":{"tool_calls":[{"id":"a"},{"id":"b"}]}}]}`, 2},
		{"application/json", `{"choices":[{"message":{"content":"hi"}}]}`, 0},
		{"application/json", `{"choices":[`, 0},
		{"application/json", `{"choices":[]}`, 0},
		{"text/event-stream; charset=utf-8", "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"f\",\"arguments\":\"\"}}]}}]}\r\n\r\n" +
			"data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{}\"}}]}}]}\n\n" +
			"data: {\"choices\":[{\"index\":1,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"g\"}}]}}]}\n\n" +
			"data: [DONE]\n\n", 1},
		{"text/event-stream", "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"tool_calls\"}}]}\n\n", 0},
	} {
		if got := CountToolCalls([]byte(c.body), c.ct); got != c.want {
			t.Errorf("%s %q: %d, want %d", c.ct, c.body, got, c.want)
		}
	}
}

// Stage 21.11: a response with tool calls emits a tool-calls event with the count and adds it to
// Stats.ToolCalls (JSON and SSE); a response without them emits nothing.
func TestToolCallsEvent(t *testing.T) {
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		if strings.Contains(string(raw), `"plain"`) {
			w.Header().Set("Content-Type", "application/json")
			fmt.Fprint(w, `{"choices":[{"index":0,"message":{"role":"assistant","content":"ok"}}]}`)
			return
		}
		if !strings.Contains(string(raw), `"stream":true`) {
			w.Header().Set("Content-Type", "application/json")
		}
		testsrv.BasaltToolCalls(w, strings.Contains(string(raw), `"stream":true`))
	}))
	defer up.Close()
	var mu sync.Mutex
	var got []int
	p, err := New(Options{Upstream: up.URL, OnEvent: func(e Event) {
		if e.Type == EventToolCalls {
			mu.Lock()
			got = append(got, e.ToolCalls)
			mu.Unlock()
		}
	}})
	if err != nil {
		t.Fatal(err)
	}
	srv := httptest.NewServer(p)
	defer srv.Close()
	for _, body := range []string{`{"stream":false,"messages":[]}`, `{"stream":true,"messages":[]}`, `{"model":"plain","messages":[]}`} {
		resp, err := http.Post(srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		io.ReadAll(resp.Body)
		resp.Body.Close()
	}
	mu.Lock()
	defer mu.Unlock()
	if fmt.Sprint(got) != "[2 2]" || p.Stats().ToolCalls != 4 {
		t.Fatalf("events %v, stats %d", got, p.Stats().ToolCalls)
	}
}

// The SSE counter gives the same count when the stream arrives a byte at a time, and skips a
// line longer than maxSSELine without losing the lines after it.
func TestSSEToolCounterChunks(t *testing.T) {
	call := "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"f\"}}]}}]}\n\n"
	stream := call + call + "data: [DONE]"
	var c sseToolCounter
	for i := range len(stream) {
		c.Write([]byte{stream[i]})
	}
	if n := c.End(); n != 2 {
		t.Fatalf("byte-wise %d, want 2", n)
	}
	long := "data: {\"tool_calls\":\"" + strings.Repeat("x", maxSSELine) + "\"}\n"
	c = sseToolCounter{}
	c.Write([]byte(call + long + call + strings.TrimSuffix(call, "\n\n")))
	if n := c.End(); n != 3 {
		t.Fatalf("with a long line %d, want 3", n)
	}
}

// A stream longer than the capture limit is still counted whole (review 2.5).
func TestToolCallsPastCapture(t *testing.T) {
	call := "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"f\"}}]}}]}\n\n"
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, strings.Repeat("data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"pad\"}}]}\n\n", 50))
		for range 3 {
			fmt.Fprint(w, call)
		}
		fmt.Fprint(w, "data: [DONE]\n\n")
	}))
	defer up.Close()
	p, err := New(Options{Upstream: up.URL, MaxCapture: 256})
	if err != nil {
		t.Fatal(err)
	}
	srv := httptest.NewServer(p)
	defer srv.Close()
	resp, err := http.Post(srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(`{"stream":true,"messages":[]}`))
	if err != nil {
		t.Fatal(err)
	}
	io.ReadAll(resp.Body)
	resp.Body.Close()
	deadline := time.Now().Add(2 * time.Second)
	for p.Stats().ToolCalls != 3 && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	if n := p.Stats().ToolCalls; n != 3 {
		t.Fatalf("tool calls %d, want 3", n)
	}
}
