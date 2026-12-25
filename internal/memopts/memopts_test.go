package memopts

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"
)

func TestFamily(t *testing.T) {
	cases := map[string]string{
		"Inkling-2-Mini-GSQ-RCO-IQ3_S-ninfer-v3.ninfer":                     FamilyInkling2,
		`C:\Models\inkling2-mini.ninfer`:                                    FamilyInkling2,
		"Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer":                        FamilyQwen35Core,
		"Huihui-Qwen3.8-27B-abliterated-Swift-1.5-GSQ-RCO-IQ3_S-mtp.ninfer": FamilyQwen35Core,
		"qwen3.6-35b-a3b-nvfp4.ninfer":                                      FamilyQwen35Core,
		"Qwen3.5-9B.ninfer":                                                 FamilyQwen35Core,
		"Qwen3.8-Flash-Next-host.ninfer":                                    FamilyFlashNext,
		"Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer":                          FamilyFlashNext,
		"gemma4-31b.ninfer":                                                 FamilyNone,
		"":                                                                  FamilyNone,
	}
	for m, want := range cases {
		if got := Family(m); got != want {
			t.Errorf("Family(%q) = %q, want %q", m, got, want)
		}
	}
}

func keys(es []Entry) []string {
	var ks []string
	for _, e := range es {
		ks = append(ks, e.Key)
	}
	return ks
}

func TestForFamily(t *testing.T) {
	has := func(es []Entry, k string) bool {
		for _, e := range es {
			if e.Key == k {
				return true
			}
		}
		return false
	}
	none, ink, qw := For(FamilyNone), For(FamilyInkling2), For(FamilyQwen35Core)
	if has(none, "loop-kv") || has(none, "gdn-state-fp16") {
		t.Fatalf("family-specific entries for no family: %v", keys(none))
	}
	if !has(ink, "loop-kv") || has(ink, "gdn-state-fp16") {
		t.Fatalf("inkling2: %v", keys(ink))
	}
	if has(qw, "loop-kv") || !has(qw, "gdn-state-fp16") {
		t.Fatalf("qwen35core: %v", keys(qw))
	}
	for _, e := range For(FamilyAll) {
		if e.Help == "" || e.Type == "" {
			t.Errorf("%s: missing help or type", e.Key)
		}
	}
	// the catalog is not modified by For
	a, _ := json.Marshal(For(FamilyInkling2))
	For(FamilyQwen35Core)
	b, _ := json.Marshal(For(FamilyInkling2))
	if string(a) != string(b) {
		t.Fatal("For mutates the catalog")
	}
}

func valuesOf(family, key string) []string {
	for _, e := range For(family) {
		if e.Key == key {
			return e.Values
		}
	}
	return nil
}

func TestValidate(t *testing.T) {
	ink, qw, none, fn := FamilyInkling2, FamilyQwen35Core, FamilyNone, FamilyFlashNext
	cases := []struct {
		name   string
		family string
		opts   map[string]any
		want   []string // substrings, one per problem; nil = valid
	}{
		{"empty", none, map[string]any{}, nil},
		{"free keys untouched", none, map[string]any{"foo-bar": "x", "temp": 0.7, "max-context": 1}, nil},
		{"headroom ok", none, map[string]any{"kv-headroom-mib": 0}, nil},
		{"headroom json number", none, map[string]any{"kv-headroom-mib": json.Number("512")}, nil},
		{"headroom negative", none, map[string]any{"kv-headroom-mib": -1}, []string{"kv-headroom-mib must be >= 0"}},
		{"headroom fraction", none, map[string]any{"kv-headroom-mib": 1.5}, []string{"kv-headroom-mib must be an integer"}},
		{"headroom string", none, map[string]any{"kv-headroom-mib": "big"}, []string{"kv-headroom-mib must be a number"}},
		{"allowance negative", none, map[string]any{"cuda-graph-allowance-mib": -5}, []string{"cuda-graph-allowance-mib must be >= 0"}},
		{"kv-dtype bad", none, map[string]any{"kv-dtype": "fp4"}, []string{"kv-dtype must be one of"}},
		{"kv-dtype not a string", none, map[string]any{"kv-dtype": 8}, []string{"kv-dtype must be one of"}},
		{"bool not bool", ink, map[string]any{"lm-head-q6": "yes"}, []string{"lm-head-q6 must be true or false"}},
		{"lm-head pair", ink, map[string]any{"lm-head-q6": true, "lm-head-q4": true}, []string{"lm-head-q4 and lm-head-q6 cannot be used together"}},
		{"lm-head pair one false", ink, map[string]any{"lm-head-q6": true, "lm-head-q4": false}, nil},
		{"embedding pair", ink, map[string]any{"embedding-q6": true, "embedding-q4": true}, []string{"embedding-q4 and embedding-q6 cannot be used together"}},
		{"cuda-graph false", none, map[string]any{"cuda-graph": false}, nil},
		{"rope-yarn-factor range", qw, map[string]any{"rope-yarn-factor": 4.5}, []string{"rope-yarn-factor must be 1..4"}},
		{"rope-yarn-factor low", qw, map[string]any{"rope-yarn-factor": 0.5}, []string{"rope-yarn-factor must be 1..4"}},
		{"rope-scaling range", qw, map[string]any{"rope-scaling-factor": 33}, []string{"rope-scaling-factor must be 1..32"}},
		{"rope-scaling ok", qw, map[string]any{"rope-scaling-factor": 32}, nil},
		{"rope exclusive", qw, map[string]any{"rope-yarn": true, "rope-scaling-factor": 2}, []string{"rope-scaling-factor and rope-yarn cannot be used together"}},
		{"rope exclusive factor", qw, map[string]any{"rope-yarn-factor": 2, "rope-scaling-factor": 2}, []string{"rope-scaling-factor and rope-yarn-factor cannot be used together"}},
		{"rope-yarn false with scaling", qw, map[string]any{"rope-yarn": false, "rope-scaling-factor": 2}, nil},
		{"lm-head on qwen", qw, map[string]any{"lm-head-q6": true}, []string{"lm-head-q6 is only for Inkling 2 models"}},
		{"rope on inkling", ink, map[string]any{"rope-yarn": true}, []string{"rope-yarn is only for Qwen3.5-core"}},
		{"embedding host on qwen", qw, map[string]any{"embedding-residency": "host"}, nil},
		{"embedding host on inkling", ink, map[string]any{"embedding-residency": "host"}, []string{"embedding-residency must be one of auto, device"}},
		{"kv-dtype fp8 on inkling", ink, map[string]any{"kv-dtype": "fp8"}, []string{"kv-dtype must be one of mxfp8, bf16"}},
		{"kv-dtype mxfp8 on inkling", ink, map[string]any{"kv-dtype": "mxfp8"}, nil},
		{"kv-dtype rk2v4-e8 on qwen", qw, map[string]any{"kv-dtype": "rk2v4-e8"}, nil},
		{"loop-kv on inkling", ink, map[string]any{"loop-kv": "last-full"}, nil},
		{"loop-kv bad value", ink, map[string]any{"loop-kv": "first"}, []string{"loop-kv must be one of per-pass, last-full, last-all"}},
		{"loop-kv on qwen", qw, map[string]any{"loop-kv": "last-full"}, []string{"loop-kv is only for Inkling 2 models"}},
		// family not known: no guess about it, the value is still checked
		{"loop-kv no family", none, map[string]any{"loop-kv": "last-full"}, nil},
		{"loop-kv no family, bad value", none, map[string]any{"loop-kv": "first"}, []string{"loop-kv must be one of per-pass, last-full, last-all"}},
		{"kv-resident no family", none, map[string]any{"kv-resident": "all"}, nil},
		{"embedding host no family", none, map[string]any{"embedding-residency": "host"}, nil},
		{"embedding bad no family", none, map[string]any{"embedding-residency": "disk"}, []string{"embedding-residency must be one of auto, device, host"}},
		{"kv-dtype of any family, no family", none, map[string]any{"kv-dtype": "mxfp8"}, nil},
		{"gdn on qwen", qw, map[string]any{"gdn-state-fp16": true}, nil},
		{"gdn on inkling", ink, map[string]any{"gdn-state-fp16": true}, []string{"gdn-state-fp16 is only for Qwen3.5-core"}},
		// Stage 18
		{"expert-residency host", ink, map[string]any{"expert-residency": "host"}, nil},
		{"expert-residency bad", none, map[string]any{"expert-residency": "cpu"}, []string{"expert-residency must be one of device, host, disk"}},
		{"expert-host-mib with host", ink, map[string]any{"expert-residency": "host", "expert-host-mib": json.Number("7680")}, nil},
		{"expert-host-mib alone", ink, map[string]any{"expert-host-mib": 7680}, []string{"expert-host-mib needs expert-residency = host"}},
		{"expert-host-mib with disk", ink, map[string]any{"expert-residency": "disk", "expert-host-mib": 7680}, []string{"expert-host-mib needs expert-residency = host"}},
		{"expert-host-mib negative", ink, map[string]any{"expert-residency": "host", "expert-host-mib": -1}, []string{"expert-host-mib must be >= 0"}},
		{"expert-host-mib fraction", ink, map[string]any{"expert-residency": "host", "expert-host-mib": 1.5}, []string{"expert-host-mib must be an integer"}},
		{"expert-host-mib auto", ink, map[string]any{"expert-residency": "host", "expert-host-mib": "auto"}, []string{"expert-host-mib must be a number"}},
		{"route-bias ok", ink, map[string]any{"expert-residency": "host", "expert-route-bias": 0.05}, nil},
		{"route-bias disk", ink, map[string]any{"expert-residency": "disk", "expert-route-bias": 0.1}, nil},
		{"route-bias zero", ink, map[string]any{"expert-residency": "host", "expert-route-bias": 0}, nil},
		{"route-bias on device", ink, map[string]any{"expert-route-bias": 0.05}, []string{"expert-route-bias needs expert-residency = host or disk"}},
		{"route-bias high", ink, map[string]any{"expert-residency": "host", "expert-route-bias": 2}, []string{"expert-route-bias must be 0..1"}},
		{"route-bias negative", ink, map[string]any{"expert-residency": "host", "expert-route-bias": -0.1}, []string{"expert-route-bias must be 0..1"}},
		{"host-cache 0", ink, map[string]any{"host-cache-mib": 0}, nil},
		{"host-cache auto", ink, map[string]any{"host-cache-mib": "auto"}, nil},
		{"host-cache word", ink, map[string]any{"host-cache-mib": "lots"}, []string{"host-cache-mib must be a number or auto"}},
		{"host-cache negative", ink, map[string]any{"host-cache-mib": -1}, []string{"host-cache-mib must be >= 0"}},
		{"effort low", qw, map[string]any{"default-reasoning-effort": "low"}, nil},
		{"effort bad", qw, map[string]any{"default-reasoning-effort": "huge"}, []string{"default-reasoning-effort must be one of none, minimal, low, medium, high, xhigh, max"}},
		{"reasoning-loop conclude", none, map[string]any{"reasoning-loop": "conclude"}, nil},
		{"reasoning-loop bad", none, map[string]any{"reasoning-loop": "on"}, []string{"reasoning-loop must be one of off, stop, conclude"}},
		{"vram-saving set", ink, map[string]any{"kv-dtype": "rk4v4", "expert-residency": "host", "expert-host-mib": json.Number("7680"),
			"expert-route-bias": json.Number("0.05"), "spec": "none", "host-cache-mib": json.Number("0"),
			"default-reasoning-effort": "low", "reasoning-loop": "conclude"}, nil},
		// Stage 20
		{"ngram-table", fn, map[string]any{"ngram-table": "t.ninfer"}, nil},
		{"ngram-table empty", fn, map[string]any{"ngram-table": " "}, []string{"ngram-table must be a file path"}},
		{"ngram-table number", fn, map[string]any{"ngram-table": 5}, []string{"ngram-table must be a file path"}},
		{"ngram-table on qwen", qw, map[string]any{"ngram-table": "t.ninfer"}, []string{"ngram-table is only for Qwen4 / Flash-Next models"}},
		{"ngram-residency ram", fn, map[string]any{"ngram-residency": "ram"}, nil},
		{"ngram-residency ram-hot", fn, map[string]any{"ngram-residency": "ram-hot"}, []string{"ngram-residency must be one of disk, ram"}},
		{"ngram-ram-mib unset residency", fn, map[string]any{"ngram-ram-mib": 2048}, nil},
		{"ngram-ram-mib disk", fn, map[string]any{"ngram-residency": "disk", "ngram-ram-mib": json.Number("2048")}, nil},
		{"ngram-ram-mib ram", fn, map[string]any{"ngram-residency": "ram", "ngram-ram-mib": 2048}, []string{"ngram-ram-mib needs ngram-residency = disk"}},
		{"ngram-ram-mib negative", fn, map[string]any{"ngram-ram-mib": -1}, []string{"ngram-ram-mib must be >= 0"}},
		{"kv-resident number", fn, map[string]any{"kv-resident": json.Number("65536")}, nil},
		{"kv-resident all", fn, map[string]any{"kv-resident": "all"}, nil},
		{"kv-resident auto", fn, map[string]any{"kv-resident": "auto"}, nil},
		{"kv-resident word", fn, map[string]any{"kv-resident": "most"}, []string{"kv-resident must be a number or auto or all"}},
		{"kv-resident on inkling", ink, map[string]any{"kv-resident": "all"}, []string{"kv-resident is only for Qwen4 / Flash-Next models"}},
		{"expert-cache auto", ink, map[string]any{"expert-cache-mib": "auto"}, nil},
		{"expert-cache 4096", fn, map[string]any{"expert-cache-mib": 4096}, nil},
		{"expert-cache all", fn, map[string]any{"expert-cache-mib": "all"}, []string{"expert-cache-mib must be a number or auto"}},
		{"draft-tokens with mtp", fn, map[string]any{"spec": "mtp", "draft-tokens": 2}, nil},
		{"draft-tokens with dspark", ink, map[string]any{"spec": "dspark", "draft-tokens": 7}, nil},
		{"draft-tokens alone", fn, map[string]any{"draft-tokens": 2}, []string{"draft-tokens needs spec = mtp or dflash"}},
		{"draft-tokens spec none", none, map[string]any{"spec": "none", "draft-tokens": 2}, []string{"draft-tokens needs spec"}},
		{"draft-tokens range", qw, map[string]any{"spec": "mtp", "draft-tokens": 16}, []string{"draft-tokens must be 1..15"}},
		{"kv-dtype fp16 on flashnext", fn, map[string]any{"kv-dtype": "fp16"}, nil},
		{"kv-dtype fp16 on qwen", qw, map[string]any{"kv-dtype": "fp16"}, []string{"kv-dtype must be one of"}},
		{"kv-dtype mxfp8 on flashnext", fn, map[string]any{"kv-dtype": "mxfp8"}, []string{"kv-dtype must be one of"}},
		{"rope-yarn on flashnext", fn, map[string]any{"rope-yarn": true}, nil},
		{"gdn on flashnext", fn, map[string]any{"gdn-state-fp16": true}, nil},
		{"rope-yarn on no family", none, map[string]any{"rope-yarn": true}, nil},
		{"rope-yarn on inkling 2", ink, map[string]any{"rope-yarn": true}, []string{"rope-yarn is only for Qwen3.5-core (Qwen3.5/3.6/3.8) or Qwen4 / Flash-Next models"}},
		{"embedding host on flashnext", fn, map[string]any{"embedding-residency": "host"}, []string{"embedding-residency must be one of auto, device"}},
		{"loop-kv on flashnext", fn, map[string]any{"loop-kv": "last-full"}, []string{"loop-kv is only for Inkling 2 models"}},
		{"qwen4 reference set", fn, map[string]any{"ngram-table": "t.ninfer", "model-id": "qwen4-35b-a3b",
			"expert-residency": "host", "vision": true, "max-context": 118784}, nil},
		{"several", ink, map[string]any{"kv-headroom-mib": -1, "loop-kv": "x", "lm-head-q4": true, "lm-head-q6": true},
			[]string{"kv-headroom-mib", "loop-kv must be", "lm-head-q4 and lm-head-q6"}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got := Validate(c.opts, c.family)
			if len(got) != len(c.want) {
				t.Fatalf("got %q, want %d problems %q", got, len(c.want), c.want)
			}
			for i, w := range c.want {
				if !strings.Contains(got[i], w) {
					t.Fatalf("problem %d = %q, want %q", i, got[i], w)
				}
			}
		})
	}
}

// Every enum value listed for a family validates for it; the per-family lists match §8.
func TestEnumValuesPerFamily(t *testing.T) {
	for _, fam := range []string{FamilyNone, FamilyInkling2, FamilyQwen35Core, FamilyFlashNext} {
		for _, e := range For(fam) {
			if e.Type != TypeEnum {
				continue
			}
			for _, v := range e.Values {
				if p := Validate(map[string]any{e.Key: v}, fam); p != nil {
					t.Errorf("%s %s=%s: %v", fam, e.Key, v, p)
				}
			}
		}
	}
	if v := valuesOf(FamilyInkling2, "kv-dtype"); !reflect.DeepEqual(v, inklingKV) {
		t.Errorf("inkling2 kv-dtype = %v", v)
	}
	if p := Validate(map[string]any{"kv-dtype": "mxfp8"}, FamilyQwen35Core); p == nil {
		t.Error("mxfp8 accepted for qwen35core")
	}
}

func TestExtendsContext(t *testing.T) {
	cases := []struct {
		opts map[string]any
		want bool
	}{
		{map[string]any{}, false},
		{map[string]any{"rope-yarn": false}, false},
		{map[string]any{"rope-yarn": true}, true},
		{map[string]any{"rope-yarn-factor": 1.0}, false},
		{map[string]any{"rope-yarn-factor": 2}, true},
		{map[string]any{"rope-scaling-factor": json.Number("4")}, true},
	}
	for _, c := range cases {
		if got := ExtendsContext(c.opts); got != c.want {
			t.Errorf("ExtendsContext(%v) = %v", c.opts, got)
		}
	}
}

// Stage 18 entries: typed for every family, lossy flags as in §3.1.
func TestVRAMSavingEntries(t *testing.T) {
	want := map[string]struct {
		typ      string
		lossy    bool
		lossless []string
	}{
		"expert-residency":         {TypeEnum, false, nil},
		"expert-host-mib":          {TypeInt, false, nil},
		"expert-route-bias":        {TypeFloat, true, []string{"0"}},
		"host-cache-mib":           {TypeInt, false, nil},
		"default-reasoning-effort": {TypeEnum, true, nil},
		"reasoning-loop":           {TypeEnum, true, []string{"off"}},
	}
	for _, fam := range []string{FamilyNone, FamilyInkling2, FamilyQwen35Core, FamilyFlashNext} {
		got := map[string]Entry{}
		for _, e := range For(fam) {
			got[e.Key] = e
		}
		for k, w := range want {
			e, ok := got[k]
			if !ok {
				t.Fatalf("%s missing for family %q", k, fam)
			}
			if e.Type != w.typ || e.Lossy != w.lossy || strings.Join(e.LosslessValues, ",") != strings.Join(w.lossless, ",") {
				t.Errorf("%s: %+v", k, e)
			}
		}
	}
	e, _ := Get("expert-host-mib")
	if e.Requires == nil || e.Requires.Key != "expert-residency" || strings.Join(e.Requires.Values, ",") != "host" {
		t.Fatalf("expert-host-mib requires %+v", e.Requires)
	}
	if b, _ := Get("expert-route-bias"); b.Requires == nil || strings.Join(b.Requires.Values, ",") != "host,disk" {
		t.Fatalf("expert-route-bias requires %+v", b.Requires)
	}
	if e, _ := Get("host-cache-mib"); !e.Auto {
		t.Fatal("host-cache-mib takes auto")
	}
	b, _ := json.Marshal(e)
	if !strings.Contains(string(b), `"requires":{"key":"expert-residency","values":["host"]}`) {
		t.Fatalf("json %s", b)
	}
}

func TestFlashNextFamily(t *testing.T) {
	fn := For(FamilyFlashNext)
	for _, k := range []string{"ngram-table", "ngram-residency", "ngram-ram-mib", "kv-resident", "expert-cache-mib",
		"draft-tokens", "rope-yarn", "rope-yarn-factor", "rope-scaling-factor", "gdn-state-fp16", "kv-dtype", "cuda-graph"} {
		if !contains(keys(fn), k) {
			t.Errorf("flashnext lacks %s", k)
		}
	}
	for _, k := range []string{"loop-kv", "lm-head-q6", "embedding-q4"} {
		if contains(keys(fn), k) {
			t.Errorf("flashnext has %s", k)
		}
	}
	for _, fam := range []string{FamilyNone, FamilyInkling2, FamilyQwen35Core} {
		for _, k := range []string{"ngram-table", "ngram-residency", "ngram-ram-mib", "kv-resident"} {
			if contains(keys(For(fam)), k) {
				t.Errorf("%q has %s", fam, k)
			}
		}
		if !contains(keys(For(fam)), "expert-cache-mib") || !contains(keys(For(fam)), "draft-tokens") {
			t.Errorf("%q lacks expert-cache-mib / draft-tokens", fam)
		}
	}
	if got := valuesOf(FamilyFlashNext, "kv-dtype"); !reflect.DeepEqual(got, []string{"bf16", "fp16", "int8", "fp8", "rk8v4", "rk4v4", "rk4v4-e8", "rk2v4-e8", "nvfp4", "k8v4", "bf16p"}) {
		t.Errorf("flashnext kv-dtype %v", got)
	}
	if got := valuesOf(FamilyFlashNext, "embedding-residency"); !reflect.DeepEqual(got, []string{"auto", "device"}) {
		t.Errorf("flashnext embedding-residency %v", got)
	}
	if got := valuesOf(FamilyFlashNext, "vision-residency"); !reflect.DeepEqual(got, []string{"resident"}) {
		t.Errorf("flashnext vision %v", got)
	}
	for _, fam := range []string{FamilyNone, FamilyInkling2, FamilyQwen35Core} {
		if len(valuesOf(fam, "vision-residency")) != 3 {
			t.Errorf("%q vision restricted here", fam)
		}
	}
	e, _ := Get("kv-resident")
	if !e.Auto || !reflect.DeepEqual(e.Words, []string{"all"}) || e.Lossy {
		t.Errorf("kv-resident %+v", e)
	}
	e, _ = Get("ngram-ram-mib")
	if e.Requires == nil || !e.Requires.AllowUnset {
		t.Errorf("ngram-ram-mib %+v", e)
	}
	// the JSON the UI reads carries the new fields
	b, _ := json.Marshal(For(FamilyFlashNext))
	for _, w := range []string{`"words":["all"]`, `"allowUnset":true`, `"type":"path"`, `"families":["flashnext"]`} {
		if !strings.Contains(string(b), w) {
			t.Errorf("catalog JSON lacks %s", w)
		}
	}
}
