// Package gpu reads GPU name, memory and board power from nvidia-smi.
package gpu

import (
	"context"
	"fmt"
	"os/exec"
	"strconv"
	"strings"
	"time"

	"infer-hub/internal/winproc"
)

// Query is the nvidia-smi --query-gpu field list ParseCSV expects.
const Query = "index,name,memory.total,memory.free,memory.used,driver_version,power.draw,power.limit"

// GPU is one device.
type GPU struct {
	Index    int    `json:"index"`
	Name     string `json:"name"`
	TotalMiB int    `json:"totalMiB"`
	FreeMiB  int    `json:"freeMiB"`
	UsedMiB  int    `json:"usedMiB"`
	Driver   string `json:"driver"`
	// Board power (Stage 38); nil when nvidia-smi reports none ([N/A], [Not Supported], empty).
	PowerW      *float64 `json:"powerW,omitempty"`
	PowerLimitW *float64 `json:"powerLimitW,omitempty"`
}

// power parses one nvidia-smi power field; nil when it is not a non-negative number.
func power(s string) *float64 {
	v, err := strconv.ParseFloat(s, 64)
	if err != nil || v < 0 || v != v {
		return nil
	}
	return &v
}

// ParseCSV parses `nvidia-smi --query-gpu=<Query> --format=csv,noheader,nounits` output.
// Names may contain commas; lines that do not parse are skipped. Power fields that are not
// numbers leave PowerW / PowerLimitW nil and the rest of the line is kept.
func ParseCSV(text string) []GPU {
	gpus := []GPU{}
	for _, line := range strings.Split(text, "\n") {
		c := strings.Split(strings.TrimSpace(line), ",")
		if len(c) < 8 {
			continue
		}
		for i := range c {
			c[i] = strings.TrimSpace(c[i])
		}
		n := len(c)
		pw, pl := power(c[n-2]), power(c[n-1])
		c, n = c[:n-2], n-2
		var vals [4]int
		ok := true
		for i, s := range []string{c[0], c[n-4], c[n-3], c[n-2]} {
			v, err := strconv.Atoi(s)
			if err != nil {
				ok = false
				break
			}
			vals[i] = v
		}
		if !ok {
			continue
		}
		gpus = append(gpus, GPU{Index: vals[0], Name: strings.Join(c[1:n-4], ", "),
			TotalMiB: vals[1], FreeMiB: vals[2], UsedMiB: vals[3], Driver: c[n-1], PowerW: pw, PowerLimitW: pl})
	}
	return gpus
}

// List runs nvidia-smi (exe "" = "nvidia-smi" from PATH). Errors when it is missing or fails.
func List(ctx context.Context, exe string) ([]GPU, error) {
	if exe == "" {
		exe = "nvidia-smi"
	}
	ctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	out, err := winproc.HideWindow(exec.CommandContext(ctx, exe, "--query-gpu="+Query, "--format=csv,noheader,nounits")).Output()
	if err != nil {
		return nil, fmt.Errorf("nvidia-smi: %w", err)
	}
	return ParseCSV(string(out)), nil
}
