package basalt

import (
	"testing"

	"infer-hub/internal/logparse"
)

// The 21.1 lines (§3.4).
func TestParseKinds(t *testing.T) {
	for _, c := range []struct {
		line string
		kind logparse.Kind // "" = nil
		msg  string
	}{
		{"[server] ready    http://127.0.0.1:8090/v1  (model q.basalt)", "", ""},
		{"[server] engine log: C:/x/engine.log", "", ""},
		{"[server] weights  loaded, ctx=131072 images=off", logparse.KindReady, ""},
		{"[server] weights  loaded Qwen4, ctx=8192 images=off\r", logparse.KindReady, ""},
		{"[server] error: model 'q.basalt': --config x.json: --bogus is not an engine flag", logparse.KindError,
			"model 'q.basalt': --config x.json: --bogus is not an engine flag"},
		{"[server] error: no model passed its checks", logparse.KindError, "no model passed its checks"},
		{"basalt serve: error: cannot run C:/p.exe: No such file or directory", logparse.KindError,
			"cannot run C:/p.exe: No such file or directory"},
		{"[server] error: no VRAM is left for the expert cache: it needs at least 5 slots", logparse.KindError,
			"no VRAM is left for the expert cache: it needs at least 5 slots"},
		{"[server] error: M did not load: --max-context 262144 needs 3813 MiB, 3501 MiB available; lower --max-context", logparse.KindOOM,
			"M did not load: --max-context 262144 needs 3813 MiB, 3501 MiB available; lower --max-context"},
		{"[server] error: M did not load: --max-context 1048576 needs 9787 MiB, 4063 MiB available; lower --max-context or use --kv int8", logparse.KindOOM,
			"M did not load: --max-context 1048576 needs 9787 MiB, 4063 MiB available; lower --max-context or use --kv int8"},
		{"[server] error: M did not load: the file is damaged", logparse.KindError, "M did not load: the file is damaged"},
		{"[server] error: M did not load: mtp: the draft head does not fit", logparse.KindOOM, "M did not load: mtp: the draft head does not fit"},
		{"[server] error: M did not load: mtp: the K/V state does not fit", logparse.KindOOM, "M did not load: mtp: the K/V state does not fit"},
		{"[server] error: M did not load: dflash2: the weights do not fit on the device", logparse.KindOOM, "M did not load: dflash2: the weights do not fit on the device"},
		{"[server] error: M did not load: out of memory for the drafter's scratch", logparse.KindOOM, "M did not load: out of memory for the drafter's scratch"},
		{"[server] error: M did not load: out of memory: the host refused an allocation", logparse.KindError, "M did not load: out of memory: the host refused an allocation"},
		{"[server] error: M did not load: dflash2: the drafter's shapes do not fit its section", logparse.KindError, "M did not load: dflash2: the drafter's shapes do not fit its section"},
		{"[server] error: M did not load: the geometry does not fit", logparse.KindError, "M did not load: the geometry does not fit"},
		{"[server] error: mtp: buffers do not fit", logparse.KindError, "mtp: buffers do not fit"},
		{"[server] warning: the engine did not start (try 1 of 3), retrying in 15 s", logparse.KindMonitorWarn,
			"the engine did not start (try 1 of 3), retrying in 15 s"},
		{"12-05 20:54:20 basalt: warning: RAM low: 3061 MiB free < 3072 MiB guard", logparse.KindMonitorWarn,
			"RAM low: 3061 MiB free < 3072 MiB guard"},
		{"warning: RAM low: 3061 MiB free < 3072 MiB guard", logparse.KindMonitorWarn,
			"RAM low: 3061 MiB free < 3072 MiB guard"},
		{"[server] warning: RAM low: 3061 MiB free < 3072 MiB guard", logparse.KindMonitorWarn,
			"RAM low: 3061 MiB free < 3072 MiB guard"},
		{"[server] error: s1: RAM low (5992 MiB free < 6144 MiB guard): request stopped", logparse.KindMonitorWarn,
			"RAM low (5992 MiB free < 6144 MiB guard): request stopped"},
		{"basalt: RAM low, no longer critical: 4100 MiB free", "", ""},
		{"[server] warning: max tokens reached while thinking, no answer", logparse.KindWarn,
			"max tokens reached while thinking, no answer"},
		{"[server] warning  low RAM: 3.1 of 32 GB left after experts", logparse.KindWarn, "low RAM: 3.1 of 32 GB left after experts"},
		{"2026-12-02 09:25:01.887  INFO  listening on http://127.0.0.1:8090", "", ""}, // a ninfer line
		{"", "", ""},
	} {
		ev := Parse(c.line)
		if c.kind == "" {
			if ev != nil {
				t.Errorf("%q: %+v, want nil", c.line, ev)
			}
			continue
		}
		if ev == nil || ev.Kind != c.kind || (c.msg != "" && ev.Message != c.msg) {
			t.Errorf("%q: %+v, want %s %q", c.line, ev, c.kind, c.msg)
		}
		if c.kind == logparse.KindReady && (ev.Ready == nil || ev.Ready.URL != "") {
			t.Errorf("%q: ready %+v", c.line, ev.Ready)
		}
	}
}

func TestParseDone(t *testing.T) {
	ev := Parse("[server] s1 done  pp=2036/0c 0.8s 2615t/s  tg=64 213.9t/s acc=59% dl=2.1  ttft=0.4s  end=length  hit=98.3%  pcie=0.5%")
	if ev == nil || ev.Kind != logparse.KindRequestDone {
		t.Fatal(ev)
	}
	r := ev.Request
	if r.Req != 1 || r.PromptTokens != 2036 || r.CachedTokens != 0 || r.PrefillMs != 800 || r.PrefillTokS != 2615 ||
		r.OutputTokens != 64 || r.DecodeTokS != 213.9 || *r.AcceptPct != 59 || r.WindowTokens != 2.1 || r.TTFTms != 400 ||
		r.Finish != "length" || *r.ExpertHitPct != 98.3 || *r.PCIePct != 0.5 {
		t.Fatalf("%+v", r)
	}
	// cached, no prefill rate; no drafts, no expert figures; a second slot
	r = Parse("[server] s2 done  pp=2036/2032c 0.0s  tg=3  end=tool_calls").Request
	if r.Req != 2 || r.CachedTokens != 2032 || r.PrefillTokS != 0 || r.DecodeTokS != 0 || r.AcceptPct != nil ||
		r.ExpertHitPct != nil || r.Finish != "tool_calls" || r.OutputTokens != 3 {
		t.Fatalf("%+v", r)
	}
	// a 0 % acceptance is kept
	if r := Parse("[server] s1 done  pp=10/0c  tg=20 50.0t/s acc=0%  end=stop").Request; r.AcceptPct == nil || *r.AcceptPct != 0 || r.DecodeTokS != 50 {
		t.Fatalf("%+v", r)
	}
}

// Stage 41.2: the refusal carries the numbers of an OOM.
func TestParseOOMNumbers(t *testing.T) {
	e := Parse("[server] error: M did not load: --max-context 32768 needs 2274 MiB, 1682 MiB available; lower --max-context")
	if e == nil || e.OOM == nil || *e.OOM.NeedMiB != 2274 || *e.OOM.FreeMiB != 1682 || *e.OOM.ShortMiB != 592 {
		t.Fatalf("%+v", e)
	}
}
