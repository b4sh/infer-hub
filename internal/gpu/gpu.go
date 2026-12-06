// Package gpu reads GPU name and memory from nvidia-smi.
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
const Query = "index,name,memory.total,memory.free,memory.used,driver_version"

// GPU is one device.
type GPU struct {
	Index    int    `json:"index"`
	Name     string `json:"name"`
	TotalMiB int    `json:"totalMiB"`
	FreeMiB  int    `json:"freeMiB"`
	UsedMiB  int    `json:"usedMiB"`
	Driver   string `json:"driver"`
}

// ParseCSV parses `nvidia-smi --query-gpu=<Query> --format=csv,noheader,nounits` output.
// Names may contain commas; lines that do not parse are skipped.
func ParseCSV(text string) []GPU {
	gpus := []GPU{}
	for _, line := range strings.Split(text, "\n") {
		c := strings.Split(strings.TrimSpace(line), ",")
		if len(c) < 6 {
			continue
		}
		for i := range c {
			c[i] = strings.TrimSpace(c[i])
		}
		n := len(c)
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
			TotalMiB: vals[1], FreeMiB: vals[2], UsedMiB: vals[3], Driver: c[n-1]})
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
