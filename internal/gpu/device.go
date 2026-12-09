package gpu

import (
	"encoding/json"
	"math"
	"strconv"
)

// Device is the GPU index a profile's options select (ninfer's `device`); 0 when unset or not an
// integer.
func Device(opts map[string]any) int {
	switch x := opts["device"].(type) {
	case int:
		return x
	case float64:
		if x == math.Trunc(x) {
			return int(x)
		}
	case json.Number:
		if n, err := strconv.Atoi(string(x)); err == nil {
			return n
		}
	case string:
		if n, err := strconv.Atoi(x); err == nil {
			return n
		}
	}
	return 0
}

// Find returns the GPU with nvidia-smi index idx, or nil.
func Find(gs []GPU, idx int) *GPU {
	for i := range gs {
		if gs[i].Index == idx {
			return &gs[i]
		}
	}
	return nil
}
