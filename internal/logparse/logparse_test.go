package logparse

import (
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func events(t *testing.T, file string) []*Event {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("testdata", file))
	if err != nil {
		t.Fatal(err)
	}
	var out []*Event
	for _, line := range strings.Split(string(b), "\n") {
		if ev := Parse(line); ev != nil {
			out = append(out, ev)
		}
	}
	return out
}

func ofKind(evs []*Event, k Kind) []*Event {
	var out []*Event
	for _, e := range evs {
		if e.Kind == k {
			out = append(out, e)
		}
	}
	return out
}

func ip(v int) *int { return &v }

func TestRealStartup(t *testing.T) {
	evs := events(t, "serve-ok.log")
	ready := ofKind(evs, KindReady)
	if len(ready) != 1 || *ready[0].Ready != (Ready{"http://127.0.0.1:8091", "inkling-2-mini"}) {
		t.Fatalf("ready: %+v", ready)
	}
	caps := ofKind(evs, KindCapacity)
	if len(caps) != 1 || *caps[0].Capacity != (Capacity{86016, 479.8}) {
		t.Fatalf("capacity: %+v", caps)
	}
	eng := ofKind(evs, KindEngineReady)
	if len(eng) != 1 || *eng[0].EngineReady != (EngineReady{"Inkling-2-Mini-GSQ-RCO-IQ3_S", 6.4}) {
		t.Fatalf("engine: %+v", eng)
	}
	done := ofKind(evs, KindRequestDone)
	if len(done) != 5 {
		t.Fatalf("done: %d", len(done))
	}
	want := Request{Req: 1, API: "openai-chat", Finish: "output limit", PromptTokens: 204, OutputTokens: 200,
		TTFTms: 213, TotalMs: 1600, PrefillTokS: 961.9, DecodeTokS: 142.9, Spec: "dspark", SpecAccepted: 71, SpecDrafted: 222}
	if *done[0].Request != want || done[0].Time != "2026-12-02 09:25:04.503" || done[0].Level != "INFO" {
		t.Fatalf("req#1: %+v %+v", done[0], done[0].Request)
	}
	if done[1].Request.TTFTms != 15.2 || done[1].Request.CachedTokens != 203 {
		t.Fatalf("req#2: %+v", done[1].Request)
	}
	starts := ofKind(evs, KindRequestStart)
	if len(starts) != 5 || starts[0].Request.Req != 1 || !strings.HasPrefix(starts[0].Request.Detail, "openai-chat non-stream") {
		t.Fatalf("starts: %+v", starts)
	}
	if len(ofKind(evs, KindError))+len(ofKind(evs, KindOOM))+len(ofKind(evs, KindWarn)) != 0 {
		t.Fatal("unexpected error/oom/warn")
	}
	if len(evs) != 1+1+1+5+5 { // nothing else (throughput, build, engine | …) produces events
		t.Fatalf("event count %d", len(evs))
	}
}

func TestRealOOM(t *testing.T) {
	evs := events(t, "serve-oom.log")
	if len(ofKind(evs, KindReady)) != 0 {
		t.Fatal("ready in OOM log")
	}
	ooms := ofKind(evs, KindOOM)
	if len(ooms) != 1 {
		t.Fatalf("oom: %+v", ooms)
	}
	want := OOM{ContextTokens: ip(131072), NeedMiB: ip(3060), BesideMiB: ip(512), FreeMiB: ip(3546), ShortMiB: ip(26)}
	if !reflect.DeepEqual(*ooms[0].OOM, want) {
		t.Fatalf("oom: %+v", ooms[0].OOM)
	}
	errs := ofKind(evs, KindError)
	if len(errs) != 1 || errs[0].Message != "startup failed | initializing runtime | 130 us" {
		t.Fatalf("errors: %+v", errs)
	}
}

// Stage 42.5: Muse Glimmer's real lines (ninfer 2026-12-25.5).
func TestMuseGlimmerStartLines(t *testing.T) {
	ev := Parse("2026-12-25 14:54:11.735  ERROR Muse Glimmer: the KV cache, checkpoints, prompt buffers and drafter state of 1 sequence(s) of 131072 tokens need 1071 MiB beside 761 MiB for the workspace and CUDA graphs, and 1163 MiB are free after the weights; lower --max-concurrency or --max-context")
	want := OOM{ContextTokens: ip(131072), NeedMiB: ip(1071), BesideMiB: ip(761), FreeMiB: ip(1163), ShortMiB: ip(669)}
	if ev == nil || ev.Kind != KindOOM || !reflect.DeepEqual(*ev.OOM, want) {
		t.Fatalf("%+v", ev)
	}
	ev = Parse("2026-12-25 14:53:26.355  ERROR Muse Glimmer is dense: it takes no expert options")
	if ev == nil || ev.Kind != KindError || ev.Message != "Muse Glimmer is dense: it takes no expert options" {
		t.Fatalf("%+v", ev)
	}
}

func TestRealToolMarkupRun(t *testing.T) {
	evs := events(t, "serve-toolmarkup.log")
	done := ofKind(evs, KindRequestDone)
	r := done[0].Request
	if r.PrefillTokS != 1160 || r.ToolCalls != 1 || r.Finish != "tool calls" || r.TotalMs != 2800 {
		t.Fatalf("req#1: %+v", r)
	}
	var r6 *Request
	for _, d := range done {
		if d.Request.Req == 6 {
			r6 = d.Request
		}
	}
	if r6 == nil || r6.Finish != "stop token" || r6.ToolCalls != 0 {
		t.Fatalf("req#6: %+v", r6)
	}
	tm := ofKind(evs, KindToolMarkup)
	if len(tm) != 1 || *tm[0].ToolMarkup != (ToolMarkup{6, "malformed structure"}) || tm[0].Level != "WARN" {
		t.Fatalf("markup: %+v", tm)
	}
}

func TestOOMVariants(t *testing.T) {
	e := Parse("2026-12-02 01:00:00.000  ERROR Inkling 2: the caches need more than the 3546 MiB free after the caches; lower --max-concurrency, --max-context or the prompt chunk")
	if e.Kind != KindOOM || *e.OOM.FreeMiB != 3546 || e.OOM.NeedMiB != nil || e.OOM.ShortMiB != nil {
		t.Fatalf("%+v %+v", e, e.OOM)
	}
	e = Parse("2026-12-02 09:50:48.921  ERROR Inkling 2: the workspace of 406 MiB, 0 MiB for the growing caches and 320 MiB kept free for CUDA graphs and kernel loading need more than the 154 MiB free after the caches; lower --max-concurrency, --max-context or the prompt chunk")
	if e.Kind != KindOOM || *e.OOM.NeedMiB != 726 || *e.OOM.FreeMiB != 154 || *e.OOM.ShortMiB != 572 {
		t.Fatalf("%+v", e.OOM)
	}
	// Qwen3.5-core reports bytes (real ninfer-serve 2026-12-02.1, swift-1.5-qwen3.8-27b at 262,144)
	e = Parse("2026-12-02 17:26:38.920  ERROR minimum Engine runtime reservation requires 5412083456 bytes in addition to 1073741824 bytes of automatic headroom, but only 4006608896 bytes are available after weights; lower --max-context or --kv-headroom-mib (the default --device-snapshot-slots was already lowered from 3 to 1)")
	if e.Kind != KindOOM || *e.OOM.NeedMiB != 5161 || *e.OOM.BesideMiB != 1024 || *e.OOM.FreeMiB != 3821 || *e.OOM.ShortMiB != 2364 || e.OOM.ContextTokens != nil {
		t.Fatalf("%+v", e.OOM)
	}
	// Inkling 2 with host experts (real ninfer-serve 2026-12-02.1, max-context 655,360, rk8v4,
	// vision overlay, dspark): no --max-context and no free amount, so no ShortMiB
	e = Parse("2026-12-04 00:04:35.367  ERROR Inkling 2: expert delivery needs 460 MiB beside 10788 MiB for the growing caches and 256 MiB kept free for CUDA graphs and kernel loading after workspace allocation")
	if e.Kind != KindOOM || e.OOM.NeedMiB != nil || *e.OOM.BesideMiB != 10788 || e.OOM.FreeMiB != nil || e.OOM.ShortMiB != nil {
		t.Fatalf("%+v %+v", e, e.OOM)
	}
	// Qwen4 with host experts (real ninfer-serve 2026-12-04.4, max-context 1,048,576): pinned
	// host memory runs out; no usable numbers
	e = Parse("2026-12-06 04:17:50.841  ERROR cudaMallocHost failed to pin 1024 MiB of host memory (device has 10523 MiB of 16275 MiB free; on Windows a pinned host allocation is mapped into the GPU address space and competes with it): cudaErrorMemoryAllocation: out of memory")
	if e.Kind != KindOOM || e.OOM.NeedMiB != nil || e.OOM.FreeMiB != nil || e.OOM.ShortMiB != nil {
		t.Fatalf("%+v %+v", e, e.OOM)
	}
	// the same allocation failing for another reason is a plain error
	if e := Parse("2026-12-06 04:17:50.841  ERROR cudaMallocHost failed to pin 1024 MiB of host memory: invalid argument"); e.Kind != KindError {
		t.Fatalf("%+v", e)
	}
	// --max-context without MiB is a plain error
	if e := Parse("2026-12-02 01:00:00.000  ERROR bad value for --max-context"); e.Kind != KindError {
		t.Fatalf("%+v", e)
	}
	// FATAL counts as error
	if e := Parse("2026-12-02 01:00:00.000  FATAL crashed"); e.Kind != KindError {
		t.Fatalf("%+v", e)
	}
}

func TestCapacityGiB(t *testing.T) {
	e := Parse("2026-12-02 09:59:45.226  INFO  capacity | KV 16,384 tokens, mxfp8, explicit | pages 0/0 | runtime 1.95 GiB | free 1.02 GiB")
	if e.Kind != KindCapacity || *e.Capacity != (Capacity{16384, 1044.5}) {
		t.Fatalf("%+v", e.Capacity)
	}
	// real line from the stage 2.4 check
	e = Parse("2026-12-02 14:12:15.400  INFO  capacity | KV 16,384 tokens, mxfp8, explicit | pages 0/0 | runtime 1.82 GiB | free 1.60 GiB")
	if *e.Capacity != (Capacity{16384, 1638.4}) {
		t.Fatalf("%+v", e.Capacity)
	}
}

func TestToolMarkupWarn(t *testing.T) {
	e := Parse("2026-12-02 01:00:00.000  WARN  req#7 tool markup returned as text | malformed structure")
	want := Event{Kind: KindToolMarkup, Time: "2026-12-02 01:00:00.000", Level: "WARN",
		Message: "req#7 tool markup returned as text | malformed structure", ToolMarkup: &ToolMarkup{7, "malformed structure"}}
	if !reflect.DeepEqual(*e, want) {
		t.Fatalf("%+v", e)
	}
	if e := Parse("2026-12-02 01:00:00.000  WARN  req#8 tool markup returned as text"); e.ToolMarkup.Reason != "" || e.ToolMarkup.Req != 8 {
		t.Fatalf("%+v", e.ToolMarkup)
	}
}

// Argument errors are printed as "ninfer-serve: <message>" before the usage text (§8, Stage 20.1).
func TestArgumentError(t *testing.T) {
	e := Parse("ninfer-serve: --draft-tokens requires --spec mtp|dflash|dflash2|dspark|dspine")
	if e == nil || e.Kind != KindError || e.Message != "--draft-tokens requires --spec mtp|dflash|dflash2|dspark|dspine" || e.Level != "" {
		t.Fatalf("%+v", e)
	}
	for _, l := range []string{"ninfer-serve: CUDA 13 backend", "usage: ninfer-serve [options] MODEL", "ninfer-serve 2026-12-04.4",
		"2026-12-02 01:00:00.000  INFO  ninfer-serve: something"} {
		if e := Parse(l); e != nil && e.Kind == KindError {
			t.Errorf("%q: %+v", l, e)
		}
	}
}

func TestOtherLines(t *testing.T) {
	for _, l := range []string{"ninfer-serve: CUDA 13 backend", "2026-12-02 01:00:00.000  INFO  starting engine", "", "\r"} {
		if e := Parse(l); e != nil {
			t.Errorf("%q: %+v", l, e)
		}
	}
	if e := Parse("2026-12-02 01:00:00.000  WARN  something odd"); e.Kind != KindWarn || e.Message != "something odd" {
		t.Fatalf("%+v", e)
	}
	if e := Parse("2026-12-02 01:00:00.000  ERROR boom\r"); e.Kind != KindError || e.Message != "boom" {
		t.Fatalf("%+v", e)
	}
	// ready without the model part, and from an unprefixed line
	if e := Parse("listening on http://127.0.0.1:1"); e.Kind != KindReady || e.Ready.ModelID != "" || e.Time != "" {
		t.Fatalf("%+v", e)
	}
}

func TestNum(t *testing.T) {
	cases := map[string]float64{"1,234": 1234, "1.16k": 1160, "961.9": 961.9, "x": 0, "2k": 2000}
	for in, want := range cases {
		if got := num(in); got != want {
			t.Errorf("num(%q) = %v want %v", in, got, want)
		}
	}
	if millis("1.3", "s") != 1300 || millis("15.2", "ms") != 15.2 {
		t.Fatal("millis")
	}
}

// MTP with n-gram rounds (ninfer-serve 2026-12-04.4): the mixed totals count, the ngram field is
// part of them.
func TestMixedSpeculation(t *testing.T) {
	r := parseDone(1, "openai-chat | output limit | prompt 78 | output 900 | cache 0 (0.0%) | TTFT 43.8 ms | total 5.3s | prefill 1.81k tok/s | decode 173.3 tok/s | mixed speculation accepted 506/1,193 (42.4%) | ngram 13/24 accepted, 2 rounds")
	want := Request{Req: 1, API: "openai-chat", Finish: "output limit", PromptTokens: 78, OutputTokens: 900, TTFTms: 43.8,
		TotalMs: 5300, PrefillTokS: 1810, DecodeTokS: 173.3, Spec: "mixed speculation", SpecAccepted: 506, SpecDrafted: 1193}
	if *r != want {
		t.Fatalf("got %+v\nwant %+v", *r, want)
	}
}
