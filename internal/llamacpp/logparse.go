package llamacpp

import (
	"regexp"
	"strconv"
	"strings"
	"sync"

	"infer-hub/internal/logparse"
	"infer-hub/internal/proxy"
)

// llama-server's console lines (§3.8, §8 Stage 36.1): `0.04.301.679 I srv  server_run_i: model
// loaded` (time since start, level I/W/E/D/T, source); argument errors come without the prefix.
var (
	prefixRE = regexp.MustCompile(`^(\d+\.\d{2}\.\d{3}\.\d{3})\s+([IWEDT])\s+(.*)$`)

	listeningRE = regexp.MustCompile(`server_on_li: listening on (https?://\S+)`)
	ctxRE       = regexp.MustCompile(`load_model: initializing, n_slots = (\d+), n_ctx_slot = (\d+)`)
	oomRE       = regexp.MustCompile(`allocating ([\d.]+) MiB on device \d+: cudaMalloc failed: out of memory`)
	cudaOOMRE   = regexp.MustCompile(`CUDA error: out of memory`)
	argErrRE    = regexp.MustCompile(`^(error: invalid argument: .*|error while handling argument .*)$`)
	assertRE    = regexp.MustCompile(`GGML_ASSERT\(.*\) failed`)
	// fatal start lines: anything else at level E is shown as a warning, since fitting logs E
	// lines it recovers from (`… (this warning is normal during memory fitting)`).
	fatalRE = regexp.MustCompile(`failed to open GGUF file|invalid magic characters|error loading model:|` +
		`exiting due to model loading error|failed to create context|failed to allocate buffer for kv cache|CUDA error`)

	taskRE    = regexp.MustCompile(`^slot\s+\S+:\s+id\s+(\d+)\s+\|\s+task\s+(\d+)\s+\|\s+(.*)$`)
	promptRE  = regexp.MustCompile(`^prompt eval time\s*=\s*([\d.]+) ms /\s*(\d+) tokens.*?([\d.]+) tokens per second`)
	evalRE    = regexp.MustCompile(`^eval time\s*=\s*([\d.]+) ms /\s*(\d+) tokens.*?([\d.]+) tokens per second`)
	totalRE   = regexp.MustCompile(`^total time\s*=\s*([\d.]+) ms`)
	draftRE   = regexp.MustCompile(`^draft acceptance\s*=\s*([\d.]+)\s*\(\s*(\d+) accepted /\s*(\d+) generated\)`)
	releaseRE = regexp.MustCompile(`^stop processing: n_tokens = (\d+)`)
	startRE   = regexp.MustCompile(`^processing task`)
	cancelRE  = regexp.MustCompile(`^srv\s+stop: cancel task, id_task = \d+$`)
)

// Parser turns llama-server lines into events. A request's numbers come in several lines
// (`prompt eval time`, `eval time`, `total time`, `draft acceptance`, then `stop processing`), so
// it keeps the open requests by task id and reports one request-done on the last line.
type Parser struct {
	mu    sync.Mutex
	tasks map[int]*logparse.Request
}

// NewParser makes a parser.
func NewParser() *Parser { return &Parser{tasks: map[int]*logparse.Request{}} }

const maxTasks = 256

func fnum(s string) float64 {
	f, _ := strconv.ParseFloat(s, 64)
	return f
}

func atoi(s string) int {
	n, _ := strconv.Atoi(s)
	return n
}

// Parse reads one line; nil when it carries nothing.
func (ps *Parser) Parse(line string) *logparse.Event {
	line = strings.TrimRight(line, "\r\n")
	if m := argErrRE.FindStringSubmatch(strings.TrimSpace(line)); m != nil {
		return &logparse.Event{Kind: logparse.KindError, Level: "ERROR", Message: m[1]}
	}
	if loc := assertRE.FindStringIndex(line); loc != nil {
		return &logparse.Event{Kind: logparse.KindError, Level: "ERROR", Message: strings.TrimSpace(line)}
	}
	m := prefixRE.FindStringSubmatch(line)
	if m == nil {
		return nil
	}
	ts, lvl, msg := m[1], m[2], strings.TrimSpace(m[3])
	ev := func(k logparse.Kind, level string) *logparse.Event {
		return &logparse.Event{Kind: k, Time: ts, Level: level, Message: msg}
	}
	if x := oomRE.FindStringSubmatch(msg); x != nil {
		e := ev(logparse.KindOOM, "ERROR")
		need := int(fnum(x[1]) + 0.5)
		e.OOM = &logparse.OOM{NeedMiB: &need}
		return e
	}
	if cudaOOMRE.MatchString(msg) {
		e := ev(logparse.KindOOM, "ERROR")
		e.OOM = &logparse.OOM{}
		return e
	}
	if x := listeningRE.FindStringSubmatch(msg); x != nil {
		e := ev(logparse.KindReady, "INFO")
		e.Ready = &logparse.Ready{}
		return e
	}
	if x := ctxRE.FindStringSubmatch(msg); x != nil {
		e := ev(logparse.KindCapacity, "INFO")
		e.Capacity = &logparse.Capacity{KVTokens: atoi(x[1]) * atoi(x[2]), FreeMiB: -1}
		return e
	}
	if x := taskRE.FindStringSubmatch(msg); x != nil {
		return ps.task(atoi(x[2]), strings.TrimSpace(x[3]), ev)
	}
	switch lvl {
	case "E":
		if fatalRE.MatchString(msg) && !strings.Contains(msg, "this warning is normal") {
			return ev(logparse.KindError, "ERROR")
		}
		return ev(logparse.KindWarn, "ERROR")
	case "W":
		if cancelRE.MatchString(msg) { // a client closed its request: not a server problem
			return nil
		}
		return ev(logparse.KindWarn, "WARN")
	}
	return nil
}

func (ps *Parser) task(id int, rest string, ev func(logparse.Kind, string) *logparse.Event) *logparse.Event {
	ps.mu.Lock()
	defer ps.mu.Unlock()
	if startRE.MatchString(rest) {
		if len(ps.tasks) >= maxTasks {
			ps.tasks = map[int]*logparse.Request{}
		}
		ps.tasks[id] = &logparse.Request{Req: id, API: "llamacpp"}
		e := ev(logparse.KindRequestStart, "INFO")
		e.Request = &logparse.Request{Req: id}
		return e
	}
	r := ps.tasks[id]
	if r == nil {
		r = &logparse.Request{Req: id, API: "llamacpp"}
		ps.tasks[id] = r
	}
	switch {
	case promptRE.MatchString(rest):
		x := promptRE.FindStringSubmatch(rest)
		r.PrefillMs, r.PromptTokens, r.PrefillTokS = fnum(x[1]), atoi(x[2]), fnum(x[3])
	case evalRE.MatchString(rest):
		x := evalRE.FindStringSubmatch(rest)
		r.OutputTokens, r.DecodeTokS = atoi(x[2]), fnum(x[3])
	case totalRE.MatchString(rest):
		r.TotalMs = fnum(totalRE.FindStringSubmatch(rest)[1])
	case draftRE.MatchString(rest):
		x := draftRE.FindStringSubmatch(rest)
		pct := fnum(x[1]) * 100
		r.AcceptPct = &pct
		r.SpecAccepted, r.SpecDrafted = atoi(x[2]), atoi(x[3])
	case releaseRE.MatchString(rest):
		// n_tokens = cached + new prompt + output - 1 (the last token is not in the cache yet;
		// checked on plain, cached, streamed, drafted and image requests in 36.1)
		n := atoi(releaseRE.FindStringSubmatch(rest)[1])
		delete(ps.tasks, id)
		if r.PromptTokens == 0 && r.OutputTokens == 0 && r.TotalMs == 0 {
			// cancelled (the client went away): llama-server logs no timings, only the release
			// (checked in the review of Stage 36); not a request with 0 tokens
			return nil
		}
		// OutputTokens is at least 1 when there are timings (max_tokens 0 still gives 1)
		cached := 0
		if r.PromptTokens > 0 && r.OutputTokens > 0 {
			cached = max(n-r.PromptTokens-r.OutputTokens+1, 0)
		}
		r.CachedTokens = cached
		r.PromptTokens += cached
		e := ev(logparse.KindRequestDone, "INFO")
		e.Request = r
		return e
	}
	return nil
}

// defaultParser serves Parse (one llama-server runs at a time).
var defaultParser = NewParser()

// Parse reads one llama-server line with the shared parser.
func Parse(line string) *logparse.Event { return defaultParser.Parse(line) }

// ToolMarker is the start of a tool call llama-server could not parse, per family (36.1):
// Muse Glimmer's channel markup `…<|start|>assistant to=NAME<|message|>{…}`, else the Hermes /
// Qwen `<tool_call>`.
func ToolMarker(family string) string {
	if family == "muse-glimmer" {
		return proxy.MessageMarker
	}
	return proxy.BasaltMarker
}

// FitOff: the options turn llama.cpp's fit off (it is on by default).
func FitOff(opts map[string]any) bool {
	norm, _ := rules.Check(opts)
	return norm["fit"] == "off"
}
