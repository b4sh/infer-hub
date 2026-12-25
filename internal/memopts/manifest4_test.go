package memopts

import (
	"encoding/binary"
	"reflect"
	"strings"
	"testing"

	"infer-hub/internal/memopts/memtest"
)

// Stage 42.2: format version 4.
func TestReadManifest4(t *testing.T) {
	dir := t.TempDir()
	cfg := `{"do_sample":true,"temperature":1.0,"top_p":0.95,"top_k":64}`
	p := writeFile(t, dir, "m.ninfer", memtest.File4(memtest.MuseModel, cfg))
	m, err := ReadManifest(p)
	if err != nil {
		t.Fatal(err)
	}
	if m.Version != 4 || m.TextModelType() != "muse_glimmer" || !m.IsModel() || m.IsNgramTable() || m.NeedsTable() {
		t.Fatalf("%+v", m)
	}
	if moe := MoE(p); moe == nil || *moe {
		t.Errorf("MoE %v, want dense", moeStr(moe))
	}
	if want := (map[string]float64{"temperature": 1, "top-p": 0.95, "top-k": 64}); !reflect.DeepEqual(Sampling(p), want) {
		t.Errorf("sampling %v, want %v", Sampling(p), want)
	}

	moe := writeFile(t, dir, "moe.ninfer", memtest.File4(`{"components":{"text":{"config":{"model_type":"qwen4_exp_text","num_experts":256}}}}`, ""))
	if v := MoE(moe); v == nil || !*v {
		t.Errorf("MoE file: %v", moeStr(v))
	}
	if Family(moe) != FamilyFlashNext || Sampling(moe) != nil {
		t.Errorf("MoE file: family %q, sampling %v", Family(moe), Sampling(moe))
	}
	ngram := writeFile(t, dir, "ngram.ninfer", memtest.File4(qwen4Model(248320, 3, 8, false), ""))
	if m, err := ReadManifest(ngram); err != nil || m.NeedsTable() {
		t.Errorf("v4 with an n-gram component: %+v, %v", m, err)
	}
}

func TestReadManifest4Damaged(t *testing.T) {
	le := binary.LittleEndian
	const area = headerSize
	section := func(i int) int { return area + area4Head + i*section4Size }
	for _, c := range []struct {
		name string
		edit func(b []byte) []byte
		want string
	}{
		{"version 5", func(b []byte) []byte { b[7] = 5; return b }, "format version 5 is not supported"},
		{"cut", func(b []byte) []byte { return b[:200] }, "truncated"},
		{"short area", func(b []byte) []byte { le.PutUint64(b[8:], 8); return b }, "too short"},
		{"section count", func(b []byte) []byte { le.PutUint32(b[area:], 1<<31); return b }, "too short for"},
		{"offset outside", func(b []byte) []byte { le.PutUint64(b[section(4)+8:], 1<<40); return b }, "section 9 is outside"},
		{"length outside", func(b []byte) []byte { le.PutUint64(b[section(4)+16:], ^uint64(0)); return b }, "section 9 is outside"},
		{"no manifest", func(b []byte) []byte { le.PutUint32(b[section(4):], 77); return b }, "no manifest section"},
	} {
		p := writeFile(t, t.TempDir(), "x.ninfer", c.edit(memtest.File4(memtest.MuseModel, "{}")))
		if _, err := ReadManifest(p); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: %v, want %q", c.name, err, c.want)
		}
	}
	// a bad place of the generation config only loses the sampling values
	for _, v := range []uint64{1 << 40, ^uint64(0)} {
		for _, at := range []int{24, 32} {
			b := memtest.File4(memtest.MuseModel, `{"top_k":5}`)
			objects := area + int(le.Uint64(b[section(2)+8:]))
			le.PutUint64(b[objects+object4Size+at:], v)
			p := writeFile(t, t.TempDir(), "x.ninfer", b)
			if m, err := ReadManifest(p); err != nil || m.Sampling != nil {
				t.Errorf("object field %d = %d: %v, %v", at, v, m, err)
			}
		}
	}
}
