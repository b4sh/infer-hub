package llamacpp

import (
	"testing"

	"infer-hub/internal/logparse"
)

func TestParseStartLines(t *testing.T) {
	p := NewParser()
	for _, c := range []struct {
		line string
		kind logparse.Kind
		msg  string
	}{
		{"0.04.301.747 I srv  server_on_li: listening on http://localhost:8091", logparse.KindReady, ""},
		{"0.04.301.679 I srv  server_run_i: model loaded", "", ""},
		{"0.00.115.961 I srv llama_server: initializing ...", "", ""},
		{"error: invalid argument: --bogus-opt", logparse.KindError, "error: invalid argument: --bogus-opt"},
		{"error: invalid argument: --no-metrics", logparse.KindError, ""},
		{`error while handling argument "--cache-type-k": Unsupported cache type: q3`, logparse.KindError, ""},
		{"0.00.103.996 E gguf_init_from_file: failed to open GGUF file 'C:\\x\\nope.gguf' (No such file or directory)", logparse.KindError, ""},
		{"0.00.121.386 E llama_model_load: error loading model: unknown model architecture: 'bogusarch'", logparse.KindError, ""},
		{"0.00.129.477 E gguf_init_from_reader: invalid magic characters: 'hell', expected 'GGUF'", logparse.KindError, ""},
		{"0.00.122.051 E srv server_run_i: exiting due to model loading error", logparse.KindError, "srv server_run_i: exiting due to model loading error"},
		{"D:/a/llama.cpp/llama.cpp/ggml/src/ggml-backend.cpp:329: GGML_ASSERT(buffer) failed", logparse.KindError, ""},
		{"0.04.383.084 E llama_init_from_model: failed to initialize the context: failed to allocate buffer for kv cache", logparse.KindError, ""},
		// fitting logs E lines it recovers from: a warning, not a start failure
		{"0.00.751.181 E llama_init_from_model: failed to initialize the context: dflash requires ctx_other to be set (this warning is normal during memory fitting)", logparse.KindWarn, ""},
		{"0.00.121.261 E common_fit_params: encountered an error while trying to fit params to free device memory: failed to load model", logparse.KindWarn, ""},
		{"0.00.799.407 W operator(): failed to measure the memory of the extra model, fitting without it", logparse.KindWarn, ""},
		{"0.11.317.777 W slot operator(): id 0 | task 261 | n_past was set to 3167", "", ""}, // a task line, nothing
		{"some unprefixed text", "", ""},
	} {
		ev := p.Parse(c.line)
		if c.kind == "" {
			if ev != nil {
				t.Errorf("%q: %+v", c.line, ev)
			}
			continue
		}
		if ev == nil || ev.Kind != c.kind || (c.msg != "" && ev.Message != c.msg) {
			t.Errorf("%q: %+v, want %s %q", c.line, ev, c.kind, c.msg)
		}
	}
	ev := p.Parse("0.04.380.346 E ggml_backend_cuda_buffer_type_alloc_buffer: allocating 7072.01 MiB on device 0: cudaMalloc failed: out of memory")
	if ev == nil || ev.Kind != logparse.KindOOM || ev.OOM == nil || ev.OOM.NeedMiB == nil || *ev.OOM.NeedMiB != 7072 || ev.Time != "0.04.380.346" {
		t.Fatalf("oom %+v", ev)
	}
	if ev = p.Parse("7.1s E CUDA error: out of memory"); ev != nil {
		t.Errorf("no prefix: %+v", ev)
	}
	if ev = p.Parse("0.07.136.460 E CUDA error: out of memory"); ev == nil || ev.Kind != logparse.KindOOM {
		t.Errorf("cuda oom %+v", ev)
	}
	ev = p.Parse("0.04.296.219 I srv  load_model: initializing, n_slots = 2, n_ctx_slot = 32768, kv_unified = 'false'")
	if ev == nil || ev.Kind != logparse.KindCapacity || ev.Capacity.KVTokens != 65536 || ev.Capacity.FreeMiB >= 0 {
		t.Fatalf("capacity %+v", ev)
	}
}

// The lines of one request as llama-server prints them (spacing included), 36.1.
func feed(p *Parser, task string, lines ...string) []*logparse.Event {
	var out []*logparse.Event
	for _, l := range lines {
		if ev := p.Parse("0.10.808.810 I slot print_timing: id  0 | task " + task + " | " + l); ev != nil {
			out = append(out, ev)
		}
	}
	return out
}

func TestParseRequests(t *testing.T) {
	p := NewParser()
	start := p.Parse("0.04.382.235 I slot launch_slot_: id  0 | task 0 | processing task, is_child = 0")
	if start == nil || start.Kind != logparse.KindRequestStart || start.Request.Req != 0 {
		t.Fatalf("start %+v", start)
	}
	// uncached: 3168 prompt tokens, 256 out
	evs := feed(p, "0",
		"n_gen =    160, tg =  52.69 t/s, tg_3s =  53.02 t/s",
		"prompt eval time =    1582.84 ms /  3168 tokens (    0.50 ms per token,  2001.46 tokens per second)",
		"       eval time =    4843.71 ms /   256 tokens (   18.99 ms per token,    52.65 tokens per second)",
		"      total time =    6426.56 ms /  3424 tokens",
		"   graphs reused =        254")
	if len(evs) != 0 {
		t.Fatalf("events before release: %+v", evs)
	}
	done := p.Parse("0.10.809.012 I slot      release: id  0 | task 0 | stop processing: n_tokens = 3423, truncated = 0")
	if done == nil || done.Kind != logparse.KindRequestDone {
		t.Fatalf("%+v", done)
	}
	r := done.Request
	if r.PromptTokens != 3168 || r.CachedTokens != 0 || r.OutputTokens != 256 || r.DecodeTokS != 52.65 ||
		r.PrefillTokS != 2001.46 || r.PrefillMs != 1582.84 || r.TotalMs != 6426.56 || r.AcceptPct != nil || r.API != "llamacpp" {
		t.Fatalf("%+v", r)
	}
	// cached: 1 new token of 3168; drafted request on another task interleaved
	p.Parse("0.11.317.763 I slot launch_slot_: id  0 | task 261 | processing task, is_child = 0")
	feed(p, "261", "prompt eval time =      32.52 ms /     1 tokens (   32.52 ms per token,    30.75 tokens per second)")
	feed(p, "7", "prompt eval time =     229.13 ms /   169 tokens (    1.36 ms per token,   737.58 tokens per second)",
		"       eval time =    2939.11 ms /   321 tokens (    9.18 ms per token,   108.88 tokens per second)",
		"draft acceptance = 0.71242 (  218 accepted /   306 generated), mean len =  3.14")
	feed(p, "261", "       eval time =    4862.02 ms /   256 tokens (   19.07 ms per token,    52.45 tokens per second)")
	done = p.Parse("0.16.212.382 I slot      release: id  0 | task 261 | stop processing: n_tokens = 3423, truncated = 0")
	if r = done.Request; r.PromptTokens != 3168 || r.CachedTokens != 3167 || r.OutputTokens != 256 {
		t.Fatalf("cached %+v", r)
	}
	done = p.Parse("0.09.173.216 I slot      release: id  0 | task 7 | stop processing: n_tokens = 489, truncated = 0")
	if r = done.Request; r.PromptTokens != 169 || r.CachedTokens != 0 || r.SpecAccepted != 218 || r.SpecDrafted != 306 ||
		r.AcceptPct == nil || *r.AcceptPct < 71.24 || *r.AcceptPct > 71.25 {
		t.Fatalf("drafted %+v", r)
	}
	// streamed: 13 new of 158 (cached 145); a release without numbers before it does not go negative
	feed(p, "518", "prompt eval time =      94.46 ms /    13 tokens (    7.27 ms per token,   137.63 tokens per second)",
		"       eval time =    2364.92 ms /   130 tokens (   18.33 ms per token,    54.55 tokens per second)")
	if r = p.Parse("0.19.189.452 I slot      release: id  0 | task 518 | stop processing: n_tokens = 287, truncated = 0").Request; r.PromptTokens != 158 || r.CachedTokens != 145 {
		t.Fatalf("streamed %+v", r)
	}
	// a cancelled request (the client went away; the review of Stage 36 on the real server): a
	// release without timings and a W line, neither a request nor a warning
	p.Parse("0.07.817.305 I slot launch_slot_: id  0 | task 38 | processing task, is_child = 0")
	if ev := p.Parse("0.07.823.159 W srv          stop: cancel task, id_task = 38"); ev != nil {
		t.Fatalf("cancel: %+v", ev)
	}
	if ev := p.Parse("0.07.885.274 I slot      release: id  0 | task 38 | stop processing: n_tokens = 2647, truncated = 0"); ev != nil {
		t.Fatalf("cancelled request counted: %+v", ev.Request)
	}
	if ev := p.Parse("0.19.189.452 I slot      release: id  0 | task 999 | stop processing: n_tokens = 0, truncated = 0"); ev != nil {
		t.Fatalf("bare release %+v", ev.Request)
	}
	// max_tokens 0 still generates one token: 348 of 353 cached (checked on the real server)
	feed(p, "35", "prompt eval time =      59.81 ms /     5 tokens (   11.96 ms per token,    83.60 tokens per second)",
		"       eval time =       0.00 ms /     1 tokens (    0.00 ms per token,     0.00 tokens per second)",
		"      total time =      59.81 ms /     6 tokens")
	if r = p.Parse("0.06.806.000 I slot      release: id  0 | task 35 | stop processing: n_tokens = 353, truncated = 0").Request; r.PromptTokens != 353 || r.CachedTokens != 348 {
		t.Fatalf("max_tokens 0 %+v", r)
	}
	// other W lines are still warnings
	if ev := p.Parse("0.07.823.159 W srv          load: something odd"); ev == nil || ev.Kind != logparse.KindWarn {
		t.Fatalf("%+v", ev)
	}
	if len(p.tasks) != 0 {
		t.Fatalf("open tasks %v", p.tasks)
	}
}

func TestToolMarkerAndFit(t *testing.T) {
	if ToolMarker("muse-glimmer") != "<|message|>" || ToolMarker("qwen3") != "<tool_call>" || ToolMarker("") != "<tool_call>" {
		t.Fatal("markers")
	}
	for _, c := range []struct {
		opts map[string]any
		off  bool
	}{{nil, false}, {map[string]any{"fit": "on"}, false}, {map[string]any{"fit": "off"}, true}, {map[string]any{"--FIT": "off"}, true}} {
		if FitOff(c.opts) != c.off {
			t.Errorf("%v", c.opts)
		}
	}
}
