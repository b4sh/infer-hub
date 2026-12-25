// Package testsrv is a stand-in for ninfer-serve.exe in tests. The test binary re-executes itself
// in fake-server mode: call MaybeRun from TestMain, then spawn Exe() with Env(...).
//
// Options come from `--config FILE` (ini, `key = value`, `;` comments) overridden by command-line
// `--key value` / `--flag`. Behaviour via env:
//
//	FAKE_MODE        ok (default) | hang | fatal | no-drafter | crash-after-ready | oom-no-exit |
//	                 arg-error (argument error before the usage text, exit 2; §8 Stage 20.1)
//	FAKE_FIT_CONTEXT largest max-context that "fits"; above it prints the real OOM error, exits 1
//	FAKE_DELAY_MS    delay before the ready line (default 50)
//	FAKE_REQUESTS    after ready, print this many request lines (+ a tool-markup warning at #3)
//	FAKE_ARGS_FILE   append {"argv": [...], "ini": "..."} (JSON line) to this file
//	FAKE_CHAT        markup: chat requests get raw tool markup as content (JSON or SSE) and the
//	                 server logs the "tool markup returned as text" warning
//	FAKE_CTX_TRAIN   meta.n_ctx_train in /v1/models (default 262144)
//	FAKE_DECODE      base decode tok/s in request lines (default 150)
//	FAKE_STREAM_MS   delay between SSE chunks of a normal streamed chat answer (default 40)
//
// A normal chat request with "stream": true gets SSE: reasoning_content chunks, content chunks
// (StreamReply word by word), a usage chunk and [DONE]; a client abort stops it early.
//
// `--version` prints "ninfer-serve <FakeVersion>" and exits 0. A first argument `serve` runs the
// Basalt mode instead (basalt.go).
package testsrv

import (
	"bufio"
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
	"time"
)

// EnvVar switches a test binary into fake-server mode.
const EnvVar = "INFER_HUB_FAKE_SERVE"

// Markup is the raw tool markup the fake returns in FAKE_CHAT=markup mode.
const Markup = `<|content_invoke_tool_json|>{"name":"shell","args":{"command":"echo "hi""}}<|end_message|>`

// StreamReply is the content of a normal streamed chat answer.
const StreamReply = "Hello from the fake server.\n\n```go\nfmt.Println(\"hi\")\n```\nDone."

// FakeBasaltVersion is what `--version` prints when the binary is named basalt.exe (the real
// one prints e.g. "v0.6.2").
const FakeBasaltVersion = "v0.0.0-fake"

// FakeVersion is what `--version` prints after "ninfer-serve ".
const FakeVersion = "0.0.0-fake"

// MaybeRun runs the fake server and exits when the process was started in fake-server mode.
func MaybeRun() {
	if os.Getenv(EnvVar) != "1" {
		return
	}
	os.Exit(Main(os.Args[1:], os.Stdout))
}

// Exe is the executable to spawn as the fake server (the running test binary).
func Exe() string {
	p, err := os.Executable()
	if err != nil {
		panic(err)
	}
	return p
}

// Env returns the current environment plus fake-server mode and the given FAKE_* settings.
func Env(kv ...string) []string {
	return append(append(os.Environ(), EnvVar+"=1"), kv...)
}

// ParseArgs merges `--config` ini files and command-line options (later wins).
func ParseArgs(argv []string) (map[string]string, error) {
	opts := map[string]string{}
	var cli [][2]string
	for i := 0; i < len(argv); i++ {
		a := argv[i]
		if !strings.HasPrefix(a, "--") {
			continue // positional model path
		}
		name, val := strings.TrimPrefix(a, "--"), "true"
		if eq := strings.IndexByte(name, '='); eq >= 0 {
			name, val = name[:eq], name[eq+1:]
		} else if i+1 < len(argv) && !strings.HasPrefix(argv[i+1], "--") {
			val = argv[i+1]
			i++
		}
		if name == "config" {
			if err := readIni(val, opts); err != nil {
				return nil, err
			}
			continue
		}
		cli = append(cli, [2]string{name, val})
	}
	for _, kv := range cli {
		opts[kv[0]] = kv[1]
	}
	return opts, nil
}

func readIni(path string, opts map[string]string) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" || strings.HasPrefix(line, ";") || strings.HasPrefix(line, "#") {
			continue
		}
		k, v, ok := strings.Cut(line, "=")
		if !ok {
			return fmt.Errorf("%s: bad line %q", path, line)
		}
		opts[strings.TrimSpace(k)] = strings.TrimSpace(v)
	}
	return sc.Err()
}

type fake struct {
	out     io.Writer
	mu      sync.Mutex
	reqNo   int
	modelID string
	context int
	spec    string // --spec when not none: request lines carry an acceptance figure
}

func (f *fake) log(level, msg string) {
	f.mu.Lock()
	defer f.mu.Unlock()
	ts := time.Now().UTC().Format("2006-01-02 15:04:05.000")
	fmt.Fprintf(f.out, "%s  %-5s %s\n", ts, level, msg)
}

func envInt(name string, dflt int) int {
	if v, err := strconv.Atoi(os.Getenv(name)); err == nil {
		return v
	}
	return dflt
}

// commas formats 86016 as "86,016".
func commas(n int) string {
	s := strconv.Itoa(n)
	var b strings.Builder
	for i, c := range s {
		if i > 0 && (len(s)-i)%3 == 0 {
			b.WriteByte(',')
		}
		b.WriteRune(c)
	}
	return b.String()
}

func sleepForever() {
	for {
		time.Sleep(time.Hour)
	}
}

// Main runs the fake server with the given arguments and returns its exit code.
func Main(argv []string, out io.Writer) int {
	if isLlama() { // llama-server.exe (§3.8)
		return mainLlama(argv, out)
	}
	if len(argv) > 0 && argv[0] == "serve" { // basalt.exe serve --config <json> (§3.4)
		return mainBasalt(argv[1:], out)
	}
	for _, a := range argv {
		if a == "--version" {
			if exe, _ := os.Executable(); strings.EqualFold(filepath.Base(exe), "basalt.exe") {
				fmt.Fprintln(out, FakeBasaltVersion)
				return 0
			}
			fmt.Fprintln(out, "ninfer-serve "+FakeVersion)
			return 0
		}
	}
	opts, err := ParseArgs(argv)
	if err != nil {
		fmt.Fprintf(out, "ninfer-serve: %v\n", err)
		return 2
	}
	if file := os.Getenv("FAKE_ARGS_FILE"); file != "" {
		rec := map[string]any{"argv": argv, "ini": ""}
		for i, a := range argv {
			if a == "--config" && i+1 < len(argv) {
				if b, err := os.ReadFile(argv[i+1]); err == nil {
					rec["ini"] = string(b)
				}
			}
		}
		line, _ := json.Marshal(rec)
		af, err := os.OpenFile(file, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
		if err == nil {
			af.Write(append(line, '\n'))
			af.Close()
		}
	}

	f := &fake{out: out, modelID: "fake-model", context: 8192}
	if v, ok := opts["model-id"]; ok {
		f.modelID = v
	}
	if v := opts["spec"]; v != "" && v != "none" {
		f.spec = v
	}
	if v, err := strconv.Atoi(opts["max-context"]); err == nil {
		f.context = v
	}
	port := 8080
	if v, err := strconv.Atoi(opts["port"]); err == nil {
		port = v
	}
	mode := os.Getenv("FAKE_MODE")
	if mode == "" {
		mode = "ok"
	}

	fmt.Fprintln(out, "ninfer-serve: CUDA 13 backend")
	if mode == "arg-error" {
		fmt.Fprintln(out, "ninfer-serve: --spec mtp requires --draft-tokens in [1,15]")
		fmt.Fprintln(out, "usage: ninfer-serve [options] MODEL")
		fmt.Fprintln(out, "  --spec MODE   speculative decoding")
		return 2
	}
	f.log("INFO", "starting engine")
	f.log("INFO", "loading weights | 11.1 GiB")

	switch mode {
	case "hang":
		sleepForever()
	case "fatal":
		f.log("ERROR", "cannot open model file: no such file")
		return 2
	case "refused": // the model does not take an option (real text, Muse Glimmer, Stage 42.5)
		f.log("ERROR", "startup failed | starting engine | 99.3 ms")
		f.log("ERROR", "Muse Glimmer is dense: it takes no expert options")
		return 1
	case "startup-failed": // no reason given
		f.log("ERROR", "startup failed | starting engine | 99.3 ms")
		return 1
	case "no-drafter": // the artifact has no drafter for --spec (real text, Qwen3.8 with dspark)
		f.log("ERROR", "startup failed | planning runtime | 468 ms")
		f.log("ERROR", "missing Use proposal/head@dspark/final_hidden")
		return 1
	}
	fit, hasFit := envInt("FAKE_FIT_CONTEXT", 0), os.Getenv("FAKE_FIT_CONTEXT") != ""
	if (hasFit && f.context > fit) || mode == "oom-no-exit" {
		need := 3000
		if hasFit {
			need += (f.context - fit + 32) / 64
		}
		f.log("ERROR", "startup failed | initializing runtime | 130 us")
		f.log("ERROR", fmt.Sprintf("Inkling 2: the KV caches, histories, checkpoints and drafter state of 1 sequence(s) of %d tokens need %d MiB beside 512 MiB for the workspace and CUDA graphs, and 3500 MiB are free after the weights; lower --max-concurrency or --max-context", f.context, need))
		if mode == "oom-no-exit" {
			sleepForever()
		}
		return 1
	}

	ln, err := net.Listen("tcp", fmt.Sprintf("127.0.0.1:%d", port))
	if err != nil {
		f.log("ERROR", fmt.Sprintf("cannot listen on 127.0.0.1:%d: %v", port, err))
		return 1
	}
	exit := make(chan int, 1)
	go func() {
		time.Sleep(time.Duration(envInt("FAKE_DELAY_MS", 50)) * time.Millisecond)
		free := "479.8"
		if hasFit {
			free = strconv.Itoa(50 + (fit-f.context+16)/32)
		}
		f.log("INFO", fmt.Sprintf("capacity | KV %s tokens, mxfp8, explicit | pages 0/0 | runtime 2.50 GiB | free %s MiB", commas(f.context), free))
		f.log("INFO", fmt.Sprintf("listening on http://127.0.0.1:%d | model %s | auth disabled", port, f.modelID))
		for i := 1; i <= envInt("FAKE_REQUESTS", 0); i++ {
			f.log("INFO", fmt.Sprintf("req#%d started | openai-chat non-stream | 1 message | max output 200 | thinking template default | tools 1", i))
			f.log("INFO", fmt.Sprintf("req#%d done | openai-chat | tool calls 1 | prompt 204 | output 400 | cache 0 (0.0%%) | TTFT 15.0 ms | total 2.5s | prefill 1.16k tok/s | decode %d.0 tok/s | dspark accepted 50/100 (50.0%%)", i, 100+i*10))
			if i == 3 {
				f.log("WARN", fmt.Sprintf("req#%d tool markup returned as text | malformed structure", i))
			}
		}
		if mode == "crash-after-ready" {
			time.Sleep(150 * time.Millisecond)
			exit <- 3
		}
	}()
	f.reqNo = 1000
	go http.Serve(ln, http.HandlerFunc(f.handle))
	return <-exit
}

func (f *fake) nextReq() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.reqNo++
	return f.reqNo
}

func (f *fake) handle(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("content-type", "application/json")
	if r.Method != http.MethodPost {
		json.NewEncoder(w).Encode(map[string]any{"object": "list", "data": []any{map[string]any{
			"id": f.modelID, "context_length": f.context, "max_model_len": f.context,
			"meta": map[string]any{"n_ctx_train": envInt("FAKE_CTX_TRAIN", 262144)},
		}}})
		return
	}
	raw, _ := io.ReadAll(r.Body)
	n := f.nextReq()
	if os.Getenv("FAKE_CHAT") == "markup" {
		f.answerMarkup(n, raw, w)
		return
	}
	decode := envInt("FAKE_DECODE", 150) + n%3
	spec := ""
	if f.spec != "" { // drafter on: an acceptance figure that varies per request
		acc := 50 + (n*7)%40
		spec = fmt.Sprintf(" | %s accepted %d/100 (%d.0%%)", f.spec, acc, acc)
	}
	var body struct {
		Stream bool `json:"stream"`
	}
	json.Unmarshal(raw, &body)
	if body.Stream {
		f.answerStream(n, decode, spec, w, r)
		return
	}
	f.log("INFO", fmt.Sprintf("req#%d done | openai-chat | output limit | prompt 30 | output 256 | cache 0 (0.0%%) | TTFT 20.0 ms | total 1.7s | prefill 900.0 tok/s | decode %d.0 tok/s%s", n, decode, spec))
	json.NewEncoder(w).Encode(map[string]any{"choices": []any{map[string]any{
		"index": 0, "message": map[string]any{"role": "assistant", "content": "ok"}, "finish_reason": "length",
	}}})
}

func (f *fake) answerStream(n, decode int, spec string, w http.ResponseWriter, r *http.Request) {
	w.Header().Set("content-type", "text/event-stream")
	fl, _ := w.(http.Flusher)
	delay := time.Duration(envInt("FAKE_STREAM_MS", 40)) * time.Millisecond
	send := func(v map[string]any) bool {
		b, _ := json.Marshal(v)
		fmt.Fprintf(w, "data: %s\n\n", b)
		if fl != nil {
			fl.Flush()
		}
		select {
		case <-r.Context().Done():
			return false
		case <-time.After(delay):
			return true
		}
	}
	delta := func(k, v string) map[string]any {
		return map[string]any{"choices": []any{map[string]any{"index": 0, "delta": map[string]any{k: v}}}}
	}
	out := 0
	for _, part := range strings.SplitAfter("The user says hello. Answer briefly.", " ") {
		out++
		if !send(delta("reasoning_content", part)) {
			f.log("INFO", fmt.Sprintf("req#%d cancelled by client", n))
			return
		}
	}
	for _, part := range strings.SplitAfter(StreamReply, " ") {
		out++
		if !send(delta("content", part)) {
			f.log("INFO", fmt.Sprintf("req#%d cancelled by client", n))
			return
		}
	}
	f.log("INFO", fmt.Sprintf("req#%d done | openai-chat | stop token | prompt 30 | output %d | cache 0 (0.0%%) | TTFT 20.0 ms | total 1.0s | prefill 900.0 tok/s | decode %d.0 tok/s%s", n, out, decode, spec))
	send(map[string]any{"choices": []any{map[string]any{"index": 0, "delta": map[string]any{}, "finish_reason": "stop"}},
		"usage": map[string]any{"prompt_tokens": 30, "completion_tokens": out, "total_tokens": 30 + out}})
	fmt.Fprint(w, "data: [DONE]\n\n")
}

func (f *fake) answerMarkup(n int, raw []byte, w http.ResponseWriter) {
	var body struct {
		Stream bool `json:"stream"`
	}
	json.Unmarshal(raw, &body) // answer anyway on bad JSON
	f.log("WARN", fmt.Sprintf("req#%d tool markup returned as text | malformed structure", n))
	f.log("INFO", fmt.Sprintf("req#%d done | openai-chat | stop token | prompt 30 | output 40 | cache 0 (0.0%%) | TTFT 20.0 ms | total 0.3s | prefill 900.0 tok/s | decode 140.0 tok/s", n))
	if !body.Stream {
		json.NewEncoder(w).Encode(map[string]any{"choices": []any{map[string]any{
			"index": 0, "message": map[string]any{"role": "assistant", "content": Markup}, "finish_reason": "stop",
		}}})
		return
	}
	w.Header().Set("content-type", "text/event-stream")
	fl, _ := w.(http.Flusher)
	for _, part := range []string{Markup[:20], Markup[20:]} {
		chunk, _ := json.Marshal(map[string]any{"choices": []any{map[string]any{"index": 0, "delta": map[string]any{"content": part}}}})
		fmt.Fprintf(w, "data: %s\n\n", chunk)
		if fl != nil {
			fl.Flush()
		}
	}
	end, _ := json.Marshal(map[string]any{"choices": []any{map[string]any{"index": 0, "delta": map[string]any{}, "finish_reason": "stop"}}})
	fmt.Fprintf(w, "data: %s\n\ndata: [DONE]\n\n", end)
}
