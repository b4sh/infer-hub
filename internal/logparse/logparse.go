// Package logparse turns ninfer-serve output lines into events. Pure functions, no state.
//
// Line shape: "2026-12-02 09:25:01.887  INFO  message"; some lines have no prefix.
package logparse

import (
	"math"
	"regexp"
	"strconv"
	"strings"
)

// Kind of an event.
type Kind string

const (
	KindReady        Kind = "ready"         // listening on http://…
	KindEngineReady  Kind = "engine-ready"  // engine ready | model | total Ns
	KindCapacity     Kind = "capacity"      // capacity | KV N tokens … | free X MiB|GiB
	KindRequestStart Kind = "request-start" // req#N started | …
	KindRequestDone  Kind = "request-done"  // req#N done | …
	KindToolMarkup   Kind = "tool-markup"   // WARN req#N tool markup returned as text | reason
	KindOOM          Kind = "oom"           // ERROR naming --max-context and MiB
	KindError        Kind = "error"         // any other ERROR / FATAL, or an argument error
	KindWarn         Kind = "warn"          // any other WARN
	// KindMonitorWarn: a warning the Monitor shows (Basalt: RAM guard, engine start retry; §3.4).
	KindMonitorWarn Kind = "monitor-warn"
)

// Event is one parsed line. Exactly one of the detail pointers is set for kinds that have one.
type Event struct {
	Kind    Kind   `json:"kind"`
	Time    string `json:"time,omitempty"`  // "2026-12-02 09:25:01.887", empty for unprefixed lines
	Level   string `json:"level,omitempty"` // INFO, WARN, ERROR, …
	Message string `json:"message"`         // line without time and level

	Ready       *Ready       `json:"ready,omitempty"`
	EngineReady *EngineReady `json:"engineReady,omitempty"`
	Capacity    *Capacity    `json:"capacity,omitempty"`
	Request     *Request     `json:"request,omitempty"` // request-start (Req, Detail) and request-done
	ToolMarkup  *ToolMarkup  `json:"toolMarkup,omitempty"`
	OOM         *OOM         `json:"oom,omitempty"`
}

type Ready struct {
	URL     string `json:"url"`
	ModelID string `json:"modelId,omitempty"`
}

type EngineReady struct {
	Model       string  `json:"model"`
	LoadSeconds float64 `json:"loadSeconds"`
}

type Capacity struct {
	KVTokens int     `json:"kvTokens"`
	FreeMiB  float64 `json:"freeMiB"`
}

// Request holds the fields of `req#N started` (Detail) and `req#N done` (the rest).
// Missing numeric fields are 0.
type Request struct {
	Req          int     `json:"req"`
	Detail       string  `json:"detail,omitempty"`
	API          string  `json:"api,omitempty"`
	Finish       string  `json:"finish,omitempty"` // "stop token", "output limit", "tool calls", …
	PromptTokens int     `json:"promptTokens,omitempty"`
	OutputTokens int     `json:"outputTokens,omitempty"`
	CachedTokens int     `json:"cachedTokens,omitempty"`
	ToolCalls    int     `json:"toolCalls,omitempty"`
	TTFTms       float64 `json:"ttftMs,omitempty"`
	TotalMs      float64 `json:"totalMs,omitempty"`
	PrefillTokS  float64 `json:"prefillTokS,omitempty"`
	DecodeTokS   float64 `json:"decodeTokS,omitempty"`
	Spec         string  `json:"spec,omitempty"`
	SpecAccepted int     `json:"specAccepted,omitempty"`
	SpecDrafted  int     `json:"specDrafted,omitempty"`
	// Basalt's done line (§3.4): prefill time, draft acceptance (%), tokens per window, expert
	// cache hit (%) and PCIe share (%); nil / 0 when the line has none.
	PrefillMs    float64  `json:"prefillMs,omitempty"`
	AcceptPct    *float64 `json:"acceptPct,omitempty"`
	WindowTokens float64  `json:"windowTokens,omitempty"`
	ExpertHitPct *float64 `json:"expertHitPct,omitempty"`
	PCIePct      *float64 `json:"pciePct,omitempty"`
}

type ToolMarkup struct {
	Req    int    `json:"req"`
	Reason string `json:"reason,omitempty"`
}

// OOM fields are nil when the message does not carry them.
type OOM struct {
	ContextTokens *int `json:"contextTokens,omitempty"`
	NeedMiB       *int `json:"needMiB,omitempty"`
	BesideMiB     *int `json:"besideMiB,omitempty"`
	FreeMiB       *int `json:"freeMiB,omitempty"`
	ShortMiB      *int `json:"shortMiB,omitempty"` // need + beside - free
}

var (
	prefixRE     = regexp.MustCompile(`^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d+)\s+(TRACE|DEBUG|INFO|WARN|ERROR|FATAL)\s+(.*)$`)
	readyRE      = regexp.MustCompile(`^listening on (https?://\S+)(?: \| model (\S+))?`)
	markupRE     = regexp.MustCompile(`^req#(\d+) tool markup returned as text(?: \| (.*))?$`)
	doneRE       = regexp.MustCompile(`^req#(\d+) done \| (.*)$`)
	startRE      = regexp.MustCompile(`^req#(\d+) started \| (.*)$`)
	capacityRE   = regexp.MustCompile(`^capacity \| KV ([\d,]+) tokens.*\| free ([\d.,]+) (MiB|GiB)`)
	engineRE     = regexp.MustCompile(`^engine ready \| (.*?) \| total ([\d.]+)s`)
	maxContextRE = regexp.MustCompile(`--max-context`)
	// Argument error: "ninfer-serve: <message>" printed before the usage text, no ERROR line
	// (§8, Stage 20.1). The banner "ninfer-serve: CUDA 13 backend" has the same prefix.
	argErrRE  = regexp.MustCompile(`^ninfer-serve: (.+)$`)
	bannerRE  = regexp.MustCompile(` backend$`)
	mibWordRE = regexp.MustCompile(`\b(MiB|bytes)\b`)
	// Inkling 2 with host / disk experts, at a context whose caches do not fit: "expert delivery
	// needs 460 MiB beside 10788 MiB for the growing caches and 256 MiB kept free …" (no
	// --max-context in the message, but the caches grow with it).
	growingCachesRE = regexp.MustCompile(`needs [\d,]+ MiB beside [\d,]+ MiB for the growing caches`)
	// Qwen4 with host experts at a large context (Stage 20.6, 1,048,576): the pinned host buffers
	// grow with the context and on Windows compete with the GPU address space: "cudaMallocHost
	// failed to pin 1024 MiB of host memory (device has … free; …): … out of memory". No
	// --max-context and no numbers that fit the OOM fields.
	pinnedHostRE = regexp.MustCompile(`cudaMallocHost failed to pin .*out of memory`)

	fPrompt  = regexp.MustCompile(`^prompt ([\d,]+)$`)
	fOutput  = regexp.MustCompile(`^output ([\d,]+)$`)
	fCache   = regexp.MustCompile(`^cache ([\d,]+)`)
	fTTFT    = regexp.MustCompile(`^TTFT ([\d.]+) ?(ms|s)$`)
	fTotal   = regexp.MustCompile(`^total ([\d.]+) ?(ms|s)$`)
	fPrefill = regexp.MustCompile(`^prefill ([\d.,]+k?) tok/s$`)
	fDecode  = regexp.MustCompile(`^decode ([\d.,]+k?) tok/s$`)
	fTools   = regexp.MustCompile(`^tool calls ([\d,]+)$`)
	// "dspark accepted A/D (…)"; "mixed speculation accepted A/D (…)" when n-gram rounds were used
	// too (their own "ngram a/d accepted" field is part of it)
	fSpec   = regexp.MustCompile(`^(\w+(?: \w+)*) accepted ([\d,]+)/([\d,]+)`)
	fFinish = regexp.MustCompile(`^[a-z][a-z ]*$`)

	oomCtxRE    = regexp.MustCompile(`of ([\d,]+) tokens`)
	oomNeedRE   = regexp.MustCompile(`need ([\d,]+) MiB`)
	oomBesideRE = regexp.MustCompile(`beside ([\d,]+) MiB`)
	oomFreeRE   = regexp.MustCompile(`([\d,]+) MiB are free`)
	oomFree2RE  = regexp.MustCompile(`more than the ([\d,]+) MiB free`)
	mibRE       = regexp.MustCompile(`([\d,]+) MiB`)
	// Qwen3.5-core: "minimum Engine runtime reservation requires N bytes in addition to H bytes of
	// automatic headroom, but only F bytes are available after weights; lower --max-context …"
	oomReqBytesRE   = regexp.MustCompile(`requires ([\d,]+) bytes`)
	oomExtraBytesRE = regexp.MustCompile(`in addition to ([\d,]+) bytes`)
	oomAvailBytesRE = regexp.MustCompile(`only ([\d,]+) bytes are available`)
)

// num parses "1,234" → 1234 and "1.16k" → 1160.
func num(s string) float64 {
	s = strings.ReplaceAll(s, ",", "")
	mul := 1.0
	if strings.HasSuffix(s, "k") {
		s, mul = strings.TrimSuffix(s, "k"), 1000
	}
	f, err := strconv.ParseFloat(s, 64)
	if err != nil {
		return 0
	}
	return round(f*mul, 3)
}

func inum(s string) int { return int(math.Round(num(s))) }

func round(f float64, places int) float64 {
	p := math.Pow(10, float64(places))
	return math.Round(f*p) / p
}

func millis(v, unit string) float64 {
	f := num(v)
	if unit == "s" {
		f *= 1000
	}
	return round(f, 3)
}

// Split separates the time and level prefix from the message (trailing \r removed).
func Split(line string) (time, level, message string) {
	line = strings.TrimRight(line, "\r\n")
	if m := prefixRE.FindStringSubmatch(line); m != nil {
		return m[1], m[2], m[3]
	}
	return "", "", line
}

// Parse returns the event for a line, or nil for lines that carry nothing of interest.
func Parse(line string) *Event {
	t, level, msg := Split(line)
	ev := &Event{Time: t, Level: level, Message: msg}

	if m := readyRE.FindStringSubmatch(msg); m != nil {
		ev.Kind, ev.Ready = KindReady, &Ready{URL: m[1], ModelID: m[2]}
		return ev
	}
	if m := markupRE.FindStringSubmatch(msg); m != nil {
		ev.Kind, ev.ToolMarkup = KindToolMarkup, &ToolMarkup{Req: inum(m[1]), Reason: m[2]}
		return ev
	}
	if m := doneRE.FindStringSubmatch(msg); m != nil {
		ev.Kind, ev.Request = KindRequestDone, parseDone(inum(m[1]), m[2])
		return ev
	}
	if m := startRE.FindStringSubmatch(msg); m != nil {
		ev.Kind, ev.Request = KindRequestStart, &Request{Req: inum(m[1]), Detail: m[2]}
		return ev
	}
	if m := capacityRE.FindStringSubmatch(msg); m != nil {
		free := num(m[2])
		if m[3] == "GiB" {
			free = round(free*1024, 1)
		}
		ev.Kind, ev.Capacity = KindCapacity, &Capacity{KVTokens: inum(m[1]), FreeMiB: free}
		return ev
	}
	if m := engineRE.FindStringSubmatch(msg); m != nil {
		ev.Kind, ev.EngineReady = KindEngineReady, &EngineReady{Model: m[1], LoadSeconds: num(m[2])}
		return ev
	}
	if level == "" {
		if m := argErrRE.FindStringSubmatch(msg); m != nil && !bannerRE.MatchString(m[1]) {
			ev.Kind, ev.Message = KindError, strings.TrimSpace(m[1])
			return ev
		}
	}
	switch level {
	case "ERROR", "FATAL":
		if (maxContextRE.MatchString(msg) && mibWordRE.MatchString(msg)) || growingCachesRE.MatchString(msg) {
			ev.Kind, ev.OOM = KindOOM, parseOOM(msg)
		} else if pinnedHostRE.MatchString(msg) {
			ev.Kind, ev.OOM = KindOOM, &OOM{}
		} else {
			ev.Kind = KindError
		}
		return ev
	case "WARN":
		ev.Kind = KindWarn
		return ev
	}
	return nil
}

func parseDone(req int, rest string) *Request {
	fields := strings.Split(rest, " | ")
	r := &Request{Req: req, API: strings.TrimSpace(fields[0])}
	for _, f := range fields[1:] {
		f = strings.TrimSpace(f)
		var m []string
		match := func(re *regexp.Regexp) bool { m = re.FindStringSubmatch(f); return m != nil }
		switch {
		case match(fPrompt):
			r.PromptTokens = inum(m[1])
		case match(fOutput):
			r.OutputTokens = inum(m[1])
		case match(fCache):
			r.CachedTokens = inum(m[1])
		case match(fTTFT):
			r.TTFTms = millis(m[1], m[2])
		case match(fTotal):
			r.TotalMs = millis(m[1], m[2])
		case match(fPrefill):
			r.PrefillTokS = num(m[1])
		case match(fDecode):
			r.DecodeTokS = num(m[1])
		case match(fTools):
			r.Finish, r.ToolCalls = "tool calls", inum(m[1])
		case match(fSpec):
			r.Spec, r.SpecAccepted, r.SpecDrafted = m[1], inum(m[2]), inum(m[3])
		case r.Finish == "" && fFinish.MatchString(f):
			r.Finish = f
		}
	}
	return r
}

func intp(v int) *int { return &v }

func parseOOM(msg string) *OOM {
	o := &OOM{}
	if m := oomCtxRE.FindStringSubmatch(msg); m != nil {
		o.ContextTokens = intp(inum(m[1]))
	}
	if m := oomNeedRE.FindStringSubmatch(msg); m != nil {
		o.NeedMiB = intp(inum(m[1]))
	}
	if m := oomBesideRE.FindStringSubmatch(msg); m != nil {
		o.BesideMiB = intp(inum(m[1]))
	}
	if m := oomFreeRE.FindStringSubmatch(msg); m != nil {
		o.FreeMiB = intp(inum(m[1]))
	} else if m := oomFree2RE.FindStringSubmatch(msg); m != nil {
		o.FreeMiB = intp(inum(m[1]))
	}
	bytesMiB := func(re *regexp.Regexp) *int {
		if m := re.FindStringSubmatch(msg); m != nil {
			return intp(int(num(m[1]) / (1 << 20)))
		}
		return nil
	}
	if o.NeedMiB == nil {
		o.NeedMiB = bytesMiB(oomReqBytesRE)
	}
	if o.BesideMiB == nil {
		o.BesideMiB = bytesMiB(oomExtraBytesRE)
	}
	if o.FreeMiB == nil {
		o.FreeMiB = bytesMiB(oomAvailBytesRE)
	}
	// "the workspace of 406 MiB, 0 MiB for … and 320 MiB kept free … need more than the 154 MiB free"
	if i := strings.Index(msg, "need more than the"); o.NeedMiB == nil && i > 0 {
		if parts := mibRE.FindAllStringSubmatch(msg[:i], -1); len(parts) > 0 {
			sum := 0
			for _, p := range parts {
				sum += inum(p[1])
			}
			o.NeedMiB = intp(sum)
		}
	}
	if o.NeedMiB != nil && o.FreeMiB != nil {
		short := *o.NeedMiB - *o.FreeMiB
		if o.BesideMiB != nil {
			short += *o.BesideMiB
		}
		o.ShortMiB = intp(short)
	}
	return o
}
