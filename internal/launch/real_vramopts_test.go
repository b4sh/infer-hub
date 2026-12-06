//go:build e2e

package launch

// Stage 18.1: the VRAM-saving options on the real ninfer-serve: the whole reference set on
// Inkling 2 Mini must start; each new option alone on Qwen3.8-27B is recorded
// (accepted / rejected). Needs env NINFER_SERVE, NINFER_MODELS; NINFER_VRAMOPTS_CONTEXT (default
// 131072, as in the ini; Qwen runs at 16384 so that the 27B model fits a 16 GB GPU).
// No other ninfer-serve may be running.
//
//	go test -tags e2e -run TestRealVRAMSavingOptions -v -timeout 60m ./internal/launch/

import (
	"fmt"
	"os"
	"strconv"
	"strings"
	"testing"

	"infer-hub/internal/config"
)

func TestRealVRAMSavingOptions(t *testing.T) {
	serve, modelsDir := os.Getenv("NINFER_SERVE"), os.Getenv("NINFER_MODELS")
	if serve == "" || modelsDir == "" {
		t.Skip("set NINFER_SERVE and NINFER_MODELS")
	}
	ctx := 131072
	if s := os.Getenv("NINFER_VRAMOPTS_CONTEXT"); s != "" {
		ctx, _ = strconv.Atoi(s)
	}
	var table strings.Builder
	fmt.Fprintf(&table, "\n| model | variant | result | capacity / error |\n|---|---|---|---|\n")
	run := func(model, name string, ctx int, opts map[string]any) memResult {
		p := config.DefaultProfile("vramopts", model)
		p.Options["max-context"] = ctx
		for k, v := range opts {
			p.Options[k] = v
		}
		r := runOnce(t, serve, modelsDir, &p)
		res, detail := "accepted", r.capacity
		if !r.ok {
			res, detail = "rejected", r.err
		}
		line := fmt.Sprintf("| %s | %s | %s | %s |\n", shortModel(model), name, res, detail)
		t.Log(strings.TrimSpace(line))
		table.WriteString(line)
		return r
	}
	ini := map[string]any{
		"model-id": "inkling-2-mini", "kv-dtype": "rk4v4", "expert-residency": "host", "expert-host-mib": 7680,
		"expert-route-bias": 0.05, "spec": "none", "host-cache-mib": 0, "vision": true, "vision-residency": "overlay",
		"default-reasoning-effort": "low", "reasoning-loop": "conclude",
	}
	r := run("Inkling-2-Mini-GSQ-RCO-IQ3_S-ninfer-v3.ninfer", "reference set", ctx, ini)
	qwen := "Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
	run(qwen, "baseline", 16384, nil)
	for _, v := range []struct {
		name string
		opts map[string]any
	}{
		{"expert-residency=host", map[string]any{"expert-residency": "host"}},
		{"expert-residency=host+expert-host-mib=7680", map[string]any{"expert-residency": "host", "expert-host-mib": 7680}},
		{"expert-residency=disk", map[string]any{"expert-residency": "disk"}},
		{"expert-residency=host+expert-route-bias=0.05", map[string]any{"expert-residency": "host", "expert-route-bias": 0.05}},
		{"host-cache-mib=0", map[string]any{"host-cache-mib": 0}},
		{"default-reasoning-effort=low", map[string]any{"default-reasoning-effort": "low"}},
		{"reasoning-loop=conclude", map[string]any{"reasoning-loop": "conclude"}},
	} {
		run(qwen, v.name, 16384, v.opts)
	}
	t.Log(table.String())
	if !r.ok {
		t.Fatalf("the reference set does not start on Inkling 2 Mini: %s", r.err)
	}
}
