package sysmem

import (
	"reflect"
	"testing"
)

func TestDescendants(t *testing.T) {
	tests := []struct {
		name  string
		pid   uint32
		procs []procEntry
		want  []uint32
	}{
		{"no children", 10, []procEntry{{10, 1}, {20, 1}}, nil},
		{"chain", 10, []procEntry{{10, 1}, {20, 10}, {30, 20}, {40, 30}}, []uint32{20, 30, 40}},
		{"siblings", 10, []procEntry{{10, 1}, {20, 10}, {30, 10}, {40, 20}}, []uint32{20, 30, 40}},
		{"unrelated", 10, []procEntry{{1, 0}, {10, 1}, {20, 10}, {30, 1}, {40, 30}, {50, 99}},
			[]uint32{20}},
		{"pid not in table", 10, []procEntry{{20, 10}}, []uint32{20}},
		{"reuse loop", 10, []procEntry{{10, 30}, {20, 10}, {30, 20}}, []uint32{20, 30}},
		{"self parent", 0, []procEntry{{0, 0}, {4, 0}}, []uint32{4}},
		{"empty", 10, nil, nil},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := descendants(tc.pid, tc.procs)
			if !reflect.DeepEqual(got, tc.want) {
				t.Fatalf("got %v, want %v", got, tc.want)
			}
		})
	}
}
