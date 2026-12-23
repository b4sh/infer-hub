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
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// llama.cpp mode: the test binary copied to llama-server.exe (§3.8). argv `-m MODEL --host H
// --port P --name value | --flag …`; it prints the lines recorded in 36.1. Behaviour via env:
//
//	FAKE_MODE        ok (default) | hang | arg-error (`error: invalid argument: --bogus-opt`,
//	                 exit 1) | missing-model (the open error lines, exit 1) | assert (GGML_ASSERT
//	                 at start, exit 1) | fit-warn (the fitting E line that is not fatal, then ok)
//	                 | crash-after-ready
//	FAKE_UNSET_CTX   the context without ctx-size (default 32768), logged as n_ctx_slot
//	FAKE_CTX_LINE_AFTER_MS  log n_ctx_slot this long after /health is ready (default before)
//	FAKE_FIT_CONTEXT largest ctx-size that fits with --fit off; above it the cudaMalloc OOM lines,
//	                 exit 1 (with fit on the fake starts: fit moves layers to RAM)
//	FAKE_PROMPT_FIT_CONTEXT  above it the server starts, but the first chat request ends it with
//	                 `CUDA error: out of memory` (41.1), exit 1
//	FAKE_SLOT_MIN    a chat request gets 400 when ctx-size / parallel is below it
//	(with --api-key a chat request without the key gets 401)
//	FAKE_READY       both (default) | health (no log lines) | line (/health stays 503)
//	FAKE_DELAY_MS    time from start to loaded (default 50)
//	FAKE_REQUESTS    after ready, print this many requests' lines (with draft acceptance when
//	                 --model-draft is set)
//	FAKE_ARGS_FILE   append {"argv": [...]} (JSON line)
//	FAKE_CHAT        markup: chat requests get LlamaMarkup as content (JSON or SSE); tools: two
//	                 parsed tool calls
//
// A chat request prints its lines (LlamaRequestLines) and gets a reply with usage and timings.

// LlamaMarkup is Muse Glimmer's raw tool call (36.1, chat parsing off).
const LlamaMarkup = "to=self<|message|>Need the tool.<|start|>assistant to=commentary<|message|>Checking.<|start|>assistant to=shell<|message|>{\"command\": \"echo \"hi\"}"

// LlamaRequestLines are the lines of one request (task id; 36.1's cached request: 1 new prompt
// token of 3168, 256 output tokens; drafted adds the acceptance line).
func LlamaRequestLines(task int, decode float64, drafted bool) []string {
	l := []string{
		fmt.Sprintf("slot launch_slot_: id  0 | task %d | processing task, is_child = 0", task),
		fmt.Sprintf("slot print_timing: id  0 | task %d | prompt eval time =      32.52 ms /     1 tokens (   32.52 ms per token,    30.75 tokens per second)", task),
		fmt.Sprintf("slot print_timing: id  0 | task %d |        eval time =    4862.02 ms /   256 tokens (   19.07 ms per token,    %.2f tokens per second)", task, decode),
		fmt.Sprintf("slot print_timing: id  0 | task %d |       total time =    4894.54 ms /   257 tokens", task),
	}
	if drafted {
		l = append(l, fmt.Sprintf("slot print_timing: id  0 | task %d | draft acceptance = 0.71242 (  218 accepted /   306 generated), mean len =  3.14", task))
	}
	return append(l, fmt.Sprintf("slot      release: id  0 | task %d | stop processing: n_tokens = 3423, truncated = 0", task))
}

// llamaLogger prints `M.SS.mmm.uuu L source: msg` lines like llama-server.
type llamaLogger struct {
	mu    sync.Mutex
	out   io.Writer
	start time.Time
}

func (l *llamaLogger) log(level, msg string) {
	l.mu.Lock()
	defer l.mu.Unlock()
	d := time.Since(l.start)
	us := d.Microseconds()
	fmt.Fprintf(l.out, "%d.%02d.%03d.%03d %s %s\n", us/60e6, (us/1e6)%60, (us/1000)%1000, us%1000, level, msg)
}

// mainLlama is the llama-server mode.
func mainLlama(argv []string, out io.Writer) int {
	for _, a := range argv {
		if a == "--version" {
			fmt.Fprintln(os.Stderr, "version: "+FakeLlamaVersion)
			fmt.Fprintln(os.Stderr, "built with fake for Windows x86_64")
			return 0
		}
	}
	if file := os.Getenv("FAKE_ARGS_FILE"); file != "" {
		line, _ := json.Marshal(map[string]any{"argv": argv})
		if af, err := os.OpenFile(file, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644); err == nil {
			af.Write(append(line, '\n'))
			af.Close()
		}
	}
	opts := map[string]string{}
	model := ""
	for i := 0; i < len(argv); i++ {
		a := argv[i]
		if a == "-m" && i+1 < len(argv) {
			model = argv[i+1]
			i++
			continue
		}
		if !strings.HasPrefix(a, "--") {
			continue
		}
		name, val := strings.TrimPrefix(a, "--"), "true"
		if i+1 < len(argv) && !strings.HasPrefix(argv[i+1], "--") {
			val = argv[i+1]
			i++
		}
		opts[name] = val
	}
	mode := os.Getenv("FAKE_MODE")
	lg := &llamaLogger{out: out, start: time.Now()}
	if mode == "arg-error" {
		fmt.Fprintln(out, "error: invalid argument: --bogus-opt")
		return 1
	}
	lg.log("I", "srv llama_server: initializing ...")
	lg.log("I", "srv load_model: loading model '"+model+"'")
	switch mode {
	case "missing-model":
		lg.log("E", "gguf_init_from_file: failed to open GGUF file '"+model+"' (No such file or directory)")
		lg.log("E", "llama_model_load: error loading model: llama_model_loader: failed to load model from "+model)
		lg.log("E", "common_fit_params: encountered an error while trying to fit params to free device memory: failed to load model")
		lg.log("E", "srv server_run_i: exiting due to model loading error")
		return 1
	case "assert":
		lg.log("E", "ggml_backend_cuda_buffer_type_alloc_buffer: allocating 1587.17 MiB on device 0: cudaMalloc failed: out of memory")
		fmt.Fprintln(out, "D:/a/llama.cpp/llama.cpp/ggml/src/ggml-backend.cpp:329: GGML_ASSERT(buffer) failed")
		return 1
	case "fit-warn":
		lg.log("E", "llama_init_from_model: failed to initialize the context: dflash requires ctx_other to be set (this warning is normal during memory fitting)")
		lg.log("W", "operator(): failed to measure the memory of the extra model, fitting without it: failed to create llama_context from model")
	}
	ctx := 32768 // without ctx-size: FAKE_UNSET_CTX (what fit or the model would give)
	if v, err := strconv.Atoi(os.Getenv("FAKE_UNSET_CTX")); err == nil && v > 0 {
		ctx = v
	}
	if v, err := strconv.Atoi(opts["ctx-size"]); err == nil && v > 0 {
		ctx = v
	}
	if fit := os.Getenv("FAKE_FIT_CONTEXT"); fit != "" && opts["fit"] == "off" {
		if n, _ := strconv.Atoi(fit); ctx > n {
			lg.log("E", fmt.Sprintf("ggml_backend_cuda_buffer_type_alloc_buffer: allocating %d.01 MiB on device 0: cudaMalloc failed: out of memory", ctx/150))
			lg.log("E", "llama_init_from_model: failed to initialize the context: failed to allocate buffer for kv cache")
			lg.log("E", "srv load_model: failed to create_context with model '"+model+"'")
			lg.log("E", "srv server_run_i: exiting due to model loading error")
			return 1
		}
	}
	port, _ := strconv.Atoi(opts["port"])
	ln, err := net.Listen("tcp", fmt.Sprintf("127.0.0.1:%d", port))
	if err != nil {
		lg.log("E", fmt.Sprintf("srv start: couldn't bind HTTP server socket, hostname: 127.0.0.1, port: %d", port))
		return 1
	}
	var loaded atomic.Bool
	ready := os.Getenv("FAKE_READY")
	_, drafted := opts["model-draft"]
	var task atomic.Int64
	go http.Serve(ln, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("content-type", "application/json")
		if r.URL.Path == "/health" {
			if !loaded.Load() || ready == "line" {
				w.WriteHeader(http.StatusServiceUnavailable)
				fmt.Fprint(w, `{"error":{"message":"Loading model","type":"unavailable_error","code":503}}`)
				return
			}
			fmt.Fprint(w, `{"status":"ok"}`)
			return
		}
		if r.Method != http.MethodPost {
			json.NewEncoder(w).Encode(map[string]any{"object": "list", "data": []any{map[string]any{"id": model}}})
			return
		}
		var body struct {
			Stream bool `json:"stream"`
		}
		raw, _ := io.ReadAll(r.Body)
		json.Unmarshal(raw, &body)
		if n := envInt("FAKE_PROMPT_FIT_CONTEXT", 0); n > 0 && ctx > n {
			lg.log("E", "CUDA error: out of memory")
			os.Exit(1)
		}
		if k := opts["api-key"]; k != "" && r.Header.Get("Authorization") != "Bearer "+k {
			http.Error(w, `{"error":{"message":"Invalid API Key","type":"authentication_error","code":401}}`, http.StatusUnauthorized)
			return
		}
		if slots, _ := strconv.Atoi(opts["parallel"]); ctx/max(1, slots) < envInt("FAKE_SLOT_MIN", 0) {
			http.Error(w, `{"error":{"message":"request exceeds the available context size","code":400}}`, http.StatusBadRequest)
			return
		}
		id := int(task.Add(1)) - 1
		for _, l := range LlamaRequestLines(id, 52.45, drafted) {
			lg.log("I", l)
		}
		switch os.Getenv("FAKE_CHAT") {
		case "markup":
			llamaMarkup(w, body.Stream)
			return
		case "tools":
			BasaltToolCalls(w, body.Stream)
			return
		}
		json.NewEncoder(w).Encode(map[string]any{"model": model, "choices": []any{map[string]any{
			"index": 0, "message": map[string]any{"role": "assistant", "content": "ok"}, "finish_reason": "length"}},
			"usage": map[string]any{"prompt_tokens": 3168, "completion_tokens": 256,
				"prompt_tokens_details": map[string]any{"cached_tokens": 3167}},
			"timings": map[string]any{"cache_n": 3167, "prompt_n": 1, "predicted_n": 256, "predicted_per_second": 52.45}})
	}))
	time.Sleep(time.Duration(envInt("FAKE_DELAY_MS", 50)) * time.Millisecond)
	if mode == "hang" {
		sleepForever()
	}
	ctxLine := fmt.Sprintf("srv load_model: initializing, n_slots = 1, n_ctx_slot = %d, kv_unified = 'false'", ctx)
	late := envInt("FAKE_CTX_LINE_AFTER_MS", 0)
	if late == 0 {
		lg.log("I", ctxLine)
	}
	loaded.Store(true)
	if late > 0 { // the context line after /health is ready (the log read lagging behind)
		time.Sleep(time.Duration(late) * time.Millisecond)
		lg.log("I", ctxLine)
	}
	if ready != "health" {
		lg.log("I", "srv server_run_i: model loaded")
		lg.log("I", fmt.Sprintf("srv server_on_li: listening on http://localhost:%d", port))
	}
	base := 1000
	for i := 0; i < envInt("FAKE_REQUESTS", 0); i++ {
		for _, l := range LlamaRequestLines(base+i, 50+float64(i), drafted) {
			lg.log("I", l)
		}
	}
	if mode == "crash-after-ready" {
		time.Sleep(150 * time.Millisecond)
		return 3
	}
	select {}
}

// llamaMarkup answers with LlamaMarkup as content (JSON, or SSE with the marker split).
func llamaMarkup(w http.ResponseWriter, stream bool) {
	if !stream {
		json.NewEncoder(w).Encode(map[string]any{"choices": []any{map[string]any{
			"index": 0, "message": map[string]any{"role": "assistant", "content": LlamaMarkup}, "finish_reason": "stop"}}})
		return
	}
	w.Header().Set("content-type", "text/event-stream")
	fl, _ := w.(http.Flusher)
	for _, part := range []string{LlamaMarkup[:10], LlamaMarkup[10:]} { // "<|message|>" split
		chunk, _ := json.Marshal(map[string]any{"choices": []any{map[string]any{"index": 0, "delta": map[string]any{"content": part}}}})
		fmt.Fprintf(w, "data: %s\n\n", chunk)
		if fl != nil {
			fl.Flush()
		}
	}
	end, _ := json.Marshal(map[string]any{"choices": []any{map[string]any{"index": 0, "delta": map[string]any{}, "finish_reason": "stop"}}})
	fmt.Fprintf(w, "data: %s\n\ndata: [DONE]\n\n", end)
}

// FakeLlamaVersion is the version line's text after "version: " when the binary is named
// llama-server.exe (the real one: "1.2.0-dev (build 13516, commit 8f3abefc7)", on stderr).
const FakeLlamaVersion = "0.0.0-fake (build 1, commit 0000000)"

// isLlama: the test binary was copied to llama-server.exe (§3.8).
func isLlama() bool {
	exe, _ := os.Executable()
	return strings.EqualFold(filepath.Base(exe), "llama-server.exe")
}
