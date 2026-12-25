package memopts

import (
	"encoding/json"
	"io"
	"math"
	"strconv"
)

// Sampling defaults (§3.7): the model's own values, by the engine's option name.

const (
	generationConfig  = "resource/text/generation_config.json"
	maxGenerationConf = 1 << 20
)

// SamplingKeys are ninfer's sampling options, in the editor's order.
var SamplingKeys = []string{"temperature", "top-p", "top-k", "min-p", "presence-penalty", "frequency-penalty", "seed"}

// generationKeys: generation_config.json key -> option. ninfer has no repetition penalty.
var generationKeys = map[string]string{"temperature": "temperature", "top_p": "top-p", "top_k": "top-k", "min_p": "min-p",
	"presence_penalty": "presence-penalty", "frequency_penalty": "frequency-penalty"}

// Float32Value is the shortest decimal with the same float32 bits (0.949999988 -> 0.95).
func Float32Value(v float64) float64 {
	x, err := strconv.ParseFloat(strconv.FormatFloat(v, 'g', -1, 32), 64)
	if err != nil || math.IsInf(x, 0) {
		return v
	}
	return x
}

// JSONNumber is a finite JSON number; ok = false for null and anything else.
func JSONNumber(raw json.RawMessage) (v float64, ok bool) {
	var n *float64 // nil for JSON null
	if json.Unmarshal(raw, &n) != nil || n == nil {
		return 0, false
	}
	return *n, true
}

// readSampling reads the generation_config.json of a .ninfer file: an entry of the manifest's
// objects whose offset counts from the end of the manifest area (dataStart). A missing or
// unreadable resource or value is left out.
func readSampling(f io.ReaderAt, objects json.RawMessage, dataStart, fileSize int64) map[string]float64 {
	var objs []struct {
		ID     string `json:"id"`
		Offset int64  `json:"offset"`
		Bytes  int64  `json:"bytes"`
	}
	if json.Unmarshal(objects, &objs) != nil {
		return nil
	}
	for _, o := range objs {
		if o.ID != generationConfig {
			continue
		}
		return readGenerationConfig(f, o.Offset, o.Bytes, dataStart, fileSize)
	}
	return nil
}

// readGenerationConfig reads the sampling values of the generation_config.json of size bytes at
// dataStart + offset (nil when the place or the JSON is not valid).
func readGenerationConfig(f io.ReaderAt, offset, size, dataStart, fileSize int64) map[string]float64 {
	if size <= 0 || size > maxGenerationConf || offset < 0 || offset > fileSize-dataStart-size {
		return nil
	}
	buf := make([]byte, size)
	if _, err := f.ReadAt(buf, dataStart+offset); err != nil {
		return nil
	}
	var cfg map[string]json.RawMessage
	if json.Unmarshal(buf, &cfg) != nil {
		return nil
	}
	out := map[string]float64{}
	for from, key := range generationKeys {
		if v, ok := JSONNumber(cfg[from]); ok {
			out[key] = v
		}
	}
	return out
}

// Sampling is the model's sampling values of a .ninfer file (nil when it has none or cannot be
// read). Values outside ninfer's range are left out: written to the launch file they would stop
// the start.
func Sampling(path string) map[string]float64 {
	m, err := CachedManifest(path)
	if err != nil {
		return nil
	}
	var out map[string]float64
	for k, v := range m.Sampling {
		if e, ok := byKey[k]; ok && checkValue(e, v, FamilyNone) == "" {
			if out == nil {
				out = map[string]float64{}
			}
			out[k] = v
		}
	}
	return out
}
