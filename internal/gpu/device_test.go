package gpu

import (
	"encoding/json"
	"testing"
)

func TestDeviceAndFind(t *testing.T) {
	for _, c := range []struct {
		v    any
		want int
	}{{nil, 0}, {1, 1}, {float64(2), 2}, {1.5, 0}, {json.Number("3"), 3}, {"1", 1}, {"x", 0}, {true, 0}} {
		opts := map[string]any{}
		if c.v != nil {
			opts["device"] = c.v
		}
		if got := Device(opts); got != c.want {
			t.Errorf("%#v: %d, want %d", c.v, got, c.want)
		}
	}
	gs := []GPU{{Index: 0, Name: "a"}, {Index: 1, Name: "b"}}
	if g := Find(gs, 1); g == nil || g.Name != "b" {
		t.Fatalf("%+v", g)
	}
	if Find(gs, 2) != nil || Find(nil, 0) != nil {
		t.Fatal("missing index found")
	}
}
