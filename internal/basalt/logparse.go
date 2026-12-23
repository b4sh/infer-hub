package basalt

import (
	"regexp"
	"strconv"
	"strings"

	"infer-hub/internal/logparse"
)

// Basalt's console lines (§3.4, checked in 21.1). The server prefixes its lines with "[server] ";
// labels are padded to a column ("ready    …", "weights  …") or end with a colon ("error: …").
var (
	serverRE  = regexp.MustCompile(`^\[server\] (.*)$`)
	cliErrRE  = regexp.MustCompile(`^basalt(?: [\w-]+)?: error: (.*)$`)
	weightsRE = regexp.MustCompile(`^weights\s+loaded\b(?:.*?\bctx=(\d+))?`)
	doneRE    = regexp.MustCompile(`^s(\d+|\?) done\s+(.*)$`)
	errorRE   = regexp.MustCompile(`^error(?::\s*|\s+)(.*)$`)
	// oomRE: a start whose KV does not fit; the text after "available" varies (`; lower
	// --max-context`, `… or --max-running`, `… or use --kv int8`; §8 Stage 41.1).
	oomRE = regexp.MustCompile(`\bneeds (\d+) MiB, (\d+) MiB (?:available|free)\b`)
	// noRoomRE: other texts of a load that ran out of VRAM, without numbers (from basalt.exe:
	// "mtp: the draft head does not fit", "out of memory for the drafter's scratch"). Only in a
	// "did not load" line: running, Basalt prints similar notes and goes on. notVRAMRE: host RAM,
	// and sizes in the file that do not match ("the drafter's shapes do not fit its section").
	noRoomRE  = regexp.MustCompile(`\bdid not load: .*(?:\bout of memory\b|\bdo(?:es)? not fit(?:$|[;.,)]| on the device\b| in VRAM\b| in the free device memory\b| even without a KV floor\b)|\bno room for\b)`)
	notVRAMRE = regexp.MustCompile(`\bthe host refused\b|\bRAM\b|\bgeometry\b|\bshapes?\b`)
	warningRE = regexp.MustCompile(`^warning(?::\s*|\s+)(.*)$`)
	// Monitor warnings: the RAM guard and the engine start retry (§3.4). The guard comes as
	// `12-05 20:54:20 basalt: warning: RAM low: 3061 MiB free < 3072 MiB guard` (the engine's
	// own line, seen by hand) or, on a stopped
	// request, `RAM low (5992 MiB free < 6144 MiB guard): request stopped`; with or without a
	// prefix. "RAM low, no longer critical: …" is not a warning.
	ramLowRE = regexp.MustCompile(`RAM low(?:: | \()\d+ MiB free < \d+ MiB guard`)
	retryRE  = regexp.MustCompile(`^the engine did not start \(try \d+ of \d+\)`)

	dPP     = regexp.MustCompile(`^pp=(\d+)/(\d+)c$`)
	dTG     = regexp.MustCompile(`^tg=(\d+)$`)
	dSecs   = regexp.MustCompile(`^([\d.]+)s$`)
	dRate   = regexp.MustCompile(`^([\d.]+)t/s$`)
	dAcc    = regexp.MustCompile(`^acc=([\d.]+)%$`)
	dWindow = regexp.MustCompile(`^dl=([\d.]+)$`)
	dTTFT   = regexp.MustCompile(`^ttft=([\d.]+)s$`)
	dEnd    = regexp.MustCompile(`^end=(\S+)$`)
	dHit    = regexp.MustCompile(`^hit=([\d.]+)%$`)
	dPCIe   = regexp.MustCompile(`^pcie=([\d.]+)%$`)
)

// Parse reads one line of `basalt serve` output; nil when it carries nothing. `[server] ready`
// is not the ready signal (it comes before the options are checked, §3.4): the ready event is
// the `weights  loaded` line, with an empty URL (the supervisor knows the port).
func Parse(line string) *logparse.Event {
	line = strings.TrimRight(line, "\r\n")
	if m := cliErrRE.FindStringSubmatch(line); m != nil {
		return &logparse.Event{Kind: logparse.KindError, Level: "ERROR", Message: strings.TrimSpace(m[1])}
	}
	if loc := ramLowRE.FindStringIndex(line); loc != nil {
		return &logparse.Event{Kind: logparse.KindMonitorWarn, Level: "WARN", Message: strings.TrimSpace(line[loc[0]:])}
	}
	m := serverRE.FindStringSubmatch(line)
	if m == nil {
		return nil
	}
	msg := strings.TrimSpace(m[1])
	if m := weightsRE.FindStringSubmatch(msg); m != nil {
		return &logparse.Event{Kind: logparse.KindReady, Message: msg, Ready: &logparse.Ready{}}
	}
	if m := doneRE.FindStringSubmatch(msg); m != nil {
		slot, _ := strconv.Atoi(m[1])
		return &logparse.Event{Kind: logparse.KindRequestDone, Message: msg, Request: parseDone(slot, m[2])}
	}
	if m := errorRE.FindStringSubmatch(msg); m != nil {
		if x := oomRE.FindStringSubmatch(m[1]); x != nil {
			need, _ := strconv.Atoi(x[1])
			free, _ := strconv.Atoi(x[2])
			short := max(0, need-free)
			return &logparse.Event{Kind: logparse.KindOOM, Level: "ERROR", Message: strings.TrimSpace(m[1]),
				OOM: &logparse.OOM{NeedMiB: &need, FreeMiB: &free, ShortMiB: &short}}
		}
		if noRoomRE.MatchString(m[1]) && !notVRAMRE.MatchString(m[1]) {
			return &logparse.Event{Kind: logparse.KindOOM, Level: "ERROR", Message: strings.TrimSpace(m[1]), OOM: &logparse.OOM{}}
		}
		return &logparse.Event{Kind: logparse.KindError, Level: "ERROR", Message: strings.TrimSpace(m[1])}
	}
	if m := warningRE.FindStringSubmatch(msg); m != nil {
		text := strings.TrimSpace(m[1])
		kind := logparse.KindWarn
		if retryRE.MatchString(text) {
			kind = logparse.KindMonitorWarn
		}
		return &logparse.Event{Kind: kind, Level: "WARN", Message: text}
	}
	return nil
}

func fnum(s string) float64 {
	f, _ := strconv.ParseFloat(s, 64)
	return f
}

func fptr(s string) *float64 { f := fnum(s); return &f }

// parseDone reads the groups of a done line: `pp=P/Cc [Ts] [Rt/s]  tg=N [Rt/s] [acc=A%] [dl=D]
// [ttft=Ts]  end=E  [hit=H%  [pcie=X%]]`. Req is the slot number (s1 → 1).
func parseDone(slot int, rest string) *logparse.Request {
	r := &logparse.Request{Req: slot, API: "basalt"}
	group := ""
	for _, f := range strings.Fields(rest) {
		var m []string
		match := func(re *regexp.Regexp) bool { m = re.FindStringSubmatch(f); return m != nil }
		switch {
		case match(dPP):
			group = "pp"
			r.PromptTokens, _ = strconv.Atoi(m[1])
			r.CachedTokens, _ = strconv.Atoi(m[2])
		case match(dTG):
			group = "tg"
			r.OutputTokens, _ = strconv.Atoi(m[1])
		case match(dSecs) && group == "pp":
			r.PrefillMs = fnum(m[1]) * 1000
		case match(dRate):
			if group == "pp" {
				r.PrefillTokS = fnum(m[1])
			} else if group == "tg" {
				r.DecodeTokS = fnum(m[1])
			}
		case match(dAcc):
			r.AcceptPct = fptr(m[1])
		case match(dWindow):
			r.WindowTokens = fnum(m[1])
		case match(dTTFT):
			r.TTFTms = fnum(m[1]) * 1000
		case match(dEnd):
			r.Finish = m[1]
		case match(dHit):
			r.ExpertHitPct = fptr(m[1])
		case match(dPCIe):
			r.PCIePct = fptr(m[1])
		}
	}
	return r
}
