package testsrv

import (
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"sync"
	"sync/atomic"
	"time"
)

// Basalt mode: argv `serve --config <launch>.json [--python P]` (§3.4). It prints the lines
// recorded in 21.1. Behaviour via env (the FAKE_* of ninfer mode where they apply):
//
//	FAKE_MODE      ok (default) | hang | bad-option (unknown entry option, exit 2) | bad-python
//	               (`basalt serve: error: cannot run`, exit 1, no ready line) | vram (expert cache
//	               error, exit 1) | ram-retry (two start retries, then the resident-budget
//	               error, exit 1) | crash-after-ready
//	FAKE_FIT_CONTEXT largest max-context (times max-running with kv-pool full) that fits; above it
//	               the refusal line of 41.1, exit 1
//	FAKE_READY     both (default) | health (/health loaded, no weights line) | line (weights
//	               line, /health stays 200 with "loaded": false)
//	FAKE_DELAY_MS  time from `[server] ready` to the load (default 50)
//	FAKE_REQUESTS  after the load, print this many done lines and one RAM guard line
//	FAKE_COLD      1: the first FAKE_REQUESTS line is BasaltColdDoneLine (nothing cached)
//	FAKE_ARGS_FILE as in ninfer mode ("ini" holds the JSON)
//	FAKE_CHAT      markup: chat requests get BasaltMarkup as content (JSON or SSE); tools: two
//	               parsed tool calls (JSON, or SSE with name and arguments in separate deltas), the
//	               done line has no tool-call count, like the real one (end=stop)
//
// A chat request prints a done line and gets a reply with usage (2036 prompt, 2032 cached).

// BasaltDoneLine is the done line of request i (a cached request of the 21.1 probe).
func BasaltDoneLine(i int) string {
	return fmt.Sprintf("[server] s1 done  pp=2036/2032c 0.0s  tg=64 %d.3t/s acc=100%% dl=3.0  ttft=0.0s  end=length  hit=98.3%%  pcie=0.0%%", 340+i)
}

// BasaltColdDoneLine is the done line of an uncached request (21.1 probe): it has a prefill rate.
const BasaltColdDoneLine = "[server] s1 done  pp=2036/0c 0.8s 2615t/s  tg=64 213.9t/s acc=59% dl=2.1  ttft=0.4s  end=length  hit=98.3%  pcie=0.5%"

// BasaltOOMLine is the line of a start whose context does not fit (41.1).
func BasaltOOMLine(model string, ctx, need, free int) string {
	return fmt.Sprintf("[server] error: %s did not load: --max-context %d needs %d MiB, %d MiB available; lower --max-context", model, ctx, need, free)
}

// BasaltRAMLine is the RAM guard line the fake prints after its requests (as seen by hand).
const BasaltRAMLine = "12-05 20:54:20 basalt: warning: RAM low: 3061 MiB free < 3072 MiB guard"

// BasaltMarkup is the unparsed tool call the fake returns as content in FAKE_CHAT=markup mode
// (Basalt serve/frontend.py's form).
const BasaltMarkup = "<tool_call><function=shell>\n<parameter=command>\necho \"hi\n</parameter>\n</function>\n</tool_call>"

// basaltMarkup answers with BasaltMarkup as content (JSON or two SSE content chunks).
func basaltMarkup(w http.ResponseWriter, stream bool) {
	if !stream {
		json.NewEncoder(w).Encode(map[string]any{"choices": []any{map[string]any{
			"index": 0, "message": map[string]any{"role": "assistant", "content": BasaltMarkup}, "finish_reason": "stop"}}})
		return
	}
	w.Header().Set("content-type", "text/event-stream")
	fl, _ := w.(http.Flusher)
	for _, part := range []string{BasaltMarkup[:6], BasaltMarkup[6:]} { // the marker split across chunks
		chunk, _ := json.Marshal(map[string]any{"choices": []any{map[string]any{"index": 0, "delta": map[string]any{"content": part}}}})
		fmt.Fprintf(w, "data: %s\n\n", chunk)
		if fl != nil {
			fl.Flush()
		}
	}
	end, _ := json.Marshal(map[string]any{"choices": []any{map[string]any{"index": 0, "delta": map[string]any{}, "finish_reason": "stop"}}})
	fmt.Fprintf(w, "data: %s\n\ndata: [DONE]\n\n", end)
}

// BasaltToolCalls answers with two parsed tool calls (FAKE_CHAT=tools).
func BasaltToolCalls(w http.ResponseWriter, stream bool) {
	call := func(i int, name string) map[string]any {
		return map[string]any{"index": i, "id": fmt.Sprintf("call_%d", i), "type": "function",
			"function": map[string]any{"name": name, "arguments": `{"city": "Paris"}`}}
	}
	if !stream {
		json.NewEncoder(w).Encode(map[string]any{"choices": []any{map[string]any{"index": 0,
			"message":       map[string]any{"role": "assistant", "content": nil, "tool_calls": []any{call(0, "get_weather"), call(1, "get_time")}},
			"finish_reason": "tool_calls"}}})
		return
	}
	w.Header().Set("content-type", "text/event-stream")
	send := func(v any) {
		b, _ := json.Marshal(v)
		fmt.Fprintf(w, "data: %s\n\n", b)
	}
	for i, name := range []string{"get_weather", "get_time"} {
		send(map[string]any{"choices": []any{map[string]any{"index": 0, "delta": map[string]any{"tool_calls": []any{
			map[string]any{"index": i, "id": fmt.Sprintf("call_%d", i), "type": "function", "function": map[string]any{"name": name, "arguments": ""}}}}}}})
		send(map[string]any{"choices": []any{map[string]any{"index": 0, "delta": map[string]any{"tool_calls": []any{
			map[string]any{"index": i, "function": map[string]any{"arguments": `{"city": "Paris"}`}}}}}}})
	}
	send(map[string]any{"choices": []any{map[string]any{"index": 0, "delta": map[string]any{}, "finish_reason": "tool_calls"}}})
	fmt.Fprint(w, "data: [DONE]\n\n")
}

func mainBasalt(argv []string, out io.Writer) int {
	var cfgPath string
	for i, a := range argv {
		if a == "--config" && i+1 < len(argv) {
			cfgPath = argv[i+1]
		}
	}
	raw, err := os.ReadFile(cfgPath)
	if file := os.Getenv("FAKE_ARGS_FILE"); file != "" {
		line, _ := json.Marshal(map[string]any{"argv": append([]string{"serve"}, argv...), "ini": string(raw)})
		if af, err := os.OpenFile(file, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644); err == nil {
			af.Write(append(line, '\n'))
			af.Close()
		}
	}
	if err != nil {
		fmt.Fprintf(out, "basalt serve: error: --config: %v\n", err)
		return 2
	}
	var cfg struct {
		Models []map[string]any `json:"models"`
		Engine map[string]any   `json:"engine"`
		Server struct {
			Port int `json:"port"`
		} `json:"server"`
	}
	if err := json.Unmarshal(raw, &cfg); err != nil || len(cfg.Models) == 0 {
		fmt.Fprintf(out, "[server] error: --config %s: not a launch file\n", cfgPath)
		return 2
	}
	model, _ := cfg.Models[0]["model"].(string)
	name := filepath.Base(model)
	ctx := 8192
	if v, ok := cfg.Engine["max-context"].(float64); ok {
		ctx = int(v)
	}
	mode := os.Getenv("FAKE_MODE")
	if mode == "bad-python" {
		fmt.Fprintln(out, `basalt serve: error: cannot run C:\nope\python.exe: No such file or directory`)
		return 1
	}
	var mu sync.Mutex
	say := func(s string) {
		mu.Lock()
		defer mu.Unlock()
		fmt.Fprintln(out, s)
	}
	ln, err := net.Listen("tcp", fmt.Sprintf("127.0.0.1:%d", cfg.Server.Port))
	if err != nil {
		say(fmt.Sprintf("[server] error: cannot listen on port %d: %v", cfg.Server.Port, err))
		return 1
	}
	var loaded atomic.Bool
	ready := os.Getenv("FAKE_READY")
	go http.Serve(ln, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("content-type", "application/json")
		if r.URL.Path == "/health" {
			// like the real one (21.10): 200 with loaded false while the weights load
			if loaded.Load() && ready != "line" {
				fmt.Fprint(w, `{"status": "ok", "loaded": true, "loading": false, "service": "basalt"}`)
				return
			}
			fmt.Fprint(w, `{"status": "ok", "loaded": false, "loading": true, "service": "basalt"}`)
			return
		}
		if r.Method != http.MethodPost {
			json.NewEncoder(w).Encode(map[string]any{"object": "list", "data": []any{map[string]any{"id": name}}})
			return
		}
		var body struct {
			Stream bool `json:"stream"`
		}
		raw, _ := io.ReadAll(r.Body)
		json.Unmarshal(raw, &body)
		say(BasaltDoneLine(0))
		switch os.Getenv("FAKE_CHAT") {
		case "markup":
			basaltMarkup(w, body.Stream)
			return
		case "tools":
			BasaltToolCalls(w, body.Stream)
			return
		}
		json.NewEncoder(w).Encode(map[string]any{"choices": []any{map[string]any{
			"index": 0, "message": map[string]any{"role": "assistant", "content": "ok"}, "finish_reason": "length"}},
			"usage": map[string]any{"prompt_tokens": 2036, "completion_tokens": 64,
				"prompt_tokens_details": map[string]any{"cached_tokens": 2032}}})
	}))
	say(fmt.Sprintf("[server] ready    http://127.0.0.1:%d/v1  (model %s, loading)", cfg.Server.Port, name))
	say(`[server] engine log: C:\Users\x\.cache\basalt\fake\engine.log`)
	time.Sleep(time.Duration(envInt("FAKE_DELAY_MS", 50)) * time.Millisecond)
	switch mode {
	case "hang":
		sleepForever()
	case "bad-option":
		say(fmt.Sprintf("[server] error: model '%s': --config %s: --bogus is not an engine flag", name, cfgPath))
		say("[server] error: no model passed its checks")
		return 2
	case "vram":
		say("[server] error: no VRAM is left for the expert cache: it needs at least 512 slots (844 MiB), about 2048 MiB more than this card has free. To make room: lower --vram-reserve-mib")
		return 1
	case "ram-retry":
		for i := 1; i <= 2; i++ {
			say(fmt.Sprintf("[server] warning: the engine did not start (try %d of 3), retrying in 15 s", i))
		}
		say("[server] error: --resident-budget-gib 40 too high: free RAM minus --ram-reserve-mib holds max 9.5")
		return 1
	}
	if fit := envInt("FAKE_FIT_CONTEXT", 0); fit > 0 {
		all := ctx
		if n, ok := cfg.Models[0]["max-running"].(float64); ok && cfg.Models[0]["kv-pool"] == "full" {
			all *= int(n)
		}
		if all > fit {
			say(BasaltOOMLine(name, ctx, 1000+all/100, 1000+fit/100))
			return 1
		}
	}
	loaded.Store(true)
	if ready != "health" {
		say(fmt.Sprintf("[server] weights  loaded, ctx=%s images=off", strconv.Itoa(ctx)))
	}
	if n := envInt("FAKE_REQUESTS", 0); n > 0 {
		for i := 1; i <= n; i++ {
			if i == 1 && os.Getenv("FAKE_COLD") == "1" {
				say(BasaltColdDoneLine)
				continue
			}
			say(BasaltDoneLine(i))
		}
		say(BasaltRAMLine)
	}
	if mode == "crash-after-ready" {
		time.Sleep(150 * time.Millisecond)
		return 3
	}
	select {}
}
