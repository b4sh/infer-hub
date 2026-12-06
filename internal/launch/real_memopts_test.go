//go:build e2e

package launch

// Stage 10.1: start each memory / context option alone on the real ninfer-serve and record
// whether it is accepted and the capacity line vs. the baseline.
// Needs env NINFER_SERVE, NINFER_MODELS; NINFER_MEMOPTS_MODELS = comma-separated model files
// (default: Inkling 2 Mini and Qwen3.8-27B); NINFER_MEMOPTS_CONTEXT (default 16384).
// No other ninfer-serve may be running.
//
//	go test -tags e2e -run TestRealMemoryOptions -v -timeout 60m ./internal/launch/

import (
	"bufio"
	"fmt"
	"io"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"infer-hub/internal/config"
)

type memVariant struct {
	name string
	opts map[string]any
}

func memVariants() []memVariant {
	vs := []memVariant{{"baseline", nil}}
	add := func(name string, kv ...any) {
		o := map[string]any{}
		for i := 0; i < len(kv); i += 2 {
			o[kv[i].(string)] = kv[i+1]
		}
		vs = append(vs, memVariant{name, o})
	}
	add("kv-headroom-mib=2048", "kv-headroom-mib", 2048)
	for _, d := range []string{"bf16", "int8", "fp8", "rk8v4", "rk4v4", "rk4v4-e8", "rk2v4-e8", "nvfp4", "k8v4", "bf16p", "mxfp8"} {
		add("kv-dtype="+d, "kv-dtype", d)
	}
	add("lm-head-q6", "lm-head-q6", true)
	add("lm-head-q4", "lm-head-q4", true)
	add("lm-head-q6+q4", "lm-head-q6", true, "lm-head-q4", true)
	add("embedding-q6", "embedding-q6", true)
	add("embedding-q4", "embedding-q4", true)
	add("embedding-q6+q4", "embedding-q6", true, "embedding-q4", true)
	add("embedding-residency=device", "embedding-residency", "device")
	add("embedding-residency=host", "embedding-residency", "host")
	add("cuda-graph=false", "cuda-graph", false)
	add("cuda-graph-allowance-mib=512", "cuda-graph-allowance-mib", 512)
	add("wddm-evictable-budget", "wddm-evictable-budget", true)
	add("rope-yarn", "rope-yarn", true)
	add("rope-yarn-factor=2", "rope-yarn-factor", 2.0)
	add("rope-scaling-factor=2", "rope-scaling-factor", 2.0)
	add("rope-yarn+rope-scaling-factor", "rope-yarn", true, "rope-scaling-factor", 2.0)
	add("loop-kv=last-full", "loop-kv", "last-full")
	add("loop-kv=last-all", "loop-kv", "last-all")
	add("gdn-state-fp16", "gdn-state-fp16", true)
	return vs
}

type memResult struct {
	ok       bool
	capacity string // message of the capacity line
	err      string // first ERROR message
	lines    []string
}

func TestRealMemoryOptions(t *testing.T) {
	serve, modelsDir := os.Getenv("NINFER_SERVE"), os.Getenv("NINFER_MODELS")
	if serve == "" || modelsDir == "" {
		t.Skip("set NINFER_SERVE and NINFER_MODELS")
	}
	models := []string{"Inkling-2-Mini-GSQ-RCO-IQ3_S-ninfer-v3.ninfer", "Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"}
	if s := os.Getenv("NINFER_MEMOPTS_MODELS"); s != "" {
		models = strings.Split(s, ",")
	}
	ctx := 16384
	if s := os.Getenv("NINFER_MEMOPTS_CONTEXT"); s != "" {
		ctx, _ = strconv.Atoi(s)
	}
	only := os.Getenv("NINFER_MEMOPTS_ONLY") // optional substring filter on variant names
	var table strings.Builder
	fmt.Fprintf(&table, "\n| model | variant | result | capacity / error |\n|---|---|---|---|\n")
	for _, model := range models {
		for _, v := range memVariants() {
			if only != "" && v.name != "baseline" && !strings.Contains(v.name, only) {
				continue
			}
			p := config.DefaultProfile("memopts", model)
			p.Options["max-context"] = ctx
			for k, val := range v.opts {
				p.Options[k] = val
			}
			r := runOnce(t, serve, modelsDir, &p)
			res, detail := "accepted", r.capacity
			if !r.ok {
				res, detail = "rejected", r.err
			}
			line := fmt.Sprintf("| %s | %s | %s | %s |\n", shortModel(model), v.name, res, detail)
			t.Log(strings.TrimSpace(line))
			table.WriteString(line)
		}
	}
	t.Log(table.String())
}

func shortModel(m string) string {
	if i := strings.Index(m, "-GSQ"); i > 0 {
		return m[:i]
	}
	return m
}

// runOnce starts ninfer-serve with the profile, waits for listening or exit, then kills it.
func runOnce(t *testing.T, serve, modelsDir string, p *config.Profile) memResult {
	t.Helper()
	ini := filepath.Join(t.TempDir(), "memopts.ini")
	if _, err := Write(Input{Profile: p, ModelsDir: modelsDir, Version: "e2e", Now: time.Now()}, ini); err != nil {
		t.Fatal(err)
	}
	return runIni(t, serve, ini, nil)
}

// startTimeout is how long runIni waits for listening (NINFER_START_TIMEOUT seconds, default 240).
func startTimeout() time.Duration {
	if n, err := strconv.Atoi(os.Getenv("NINFER_START_TIMEOUT")); err == nil && n > 0 {
		return time.Duration(n) * time.Second
	}
	return 240 * time.Second
}

// runIni starts ninfer-serve with a launch file, waits for listening or exit, then kills it.
// keep, when set, receives every log line it accepts (in res.lines).
func runIni(t *testing.T, serve, ini string, keep func(string) bool) memResult {
	t.Helper()
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	port := l.Addr().(*net.TCPAddr).Port
	l.Close()
	argv := Argv(serve, ini, port)
	cmd := exec.Command(argv[0], argv[1:]...)
	cmd.Dir = filepath.Dir(serve)
	pr, pw := io.Pipe()
	cmd.Stdout, cmd.Stderr = pw, pw
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	go func() { cmd.Wait(); pw.Close() }()
	var res memResult
	ready := make(chan struct{}, 1)
	done := make(chan struct{})
	go func() {
		defer close(done)
		sc := bufio.NewScanner(pr)
		sc.Buffer(make([]byte, 64*1024), 1024*1024)
		for sc.Scan() {
			line := sc.Text()
			if keep != nil && keep(line) {
				res.lines = append(res.lines, line)
			}
			msg := line
			if i := strings.Index(line, "  "); i > 0 { // drop the timestamp
				msg = strings.TrimSpace(line[i:])
			}
			switch {
			case strings.Contains(line, "INFO  capacity |"):
				res.capacity = strings.TrimSpace(strings.TrimPrefix(msg, "INFO  capacity |"))
			case strings.Contains(line, "listening on http://"):
				select {
				case ready <- struct{}{}:
				default:
				}
			case res.err == "" && strings.HasPrefix(line, "ninfer-serve: ") && !strings.Contains(line, "backend"):
				res.err = line // argument error, printed before the usage text
			case res.err == "" && (strings.Contains(line, "ERROR") || strings.Contains(strings.ToLower(line), "error:") ||
				strings.Contains(strings.ToLower(line), "unknown option")):
				if !strings.Contains(line, "startup failed") {
					res.err = msg
				}
			}
		}
	}()
	select {
	case <-ready:
		res.ok = true
	case <-done:
	case <-time.After(startTimeout()):
		res.err = "timeout"
	}
	exec.Command("taskkill", "/T", "/F", "/PID", strconv.Itoa(cmd.Process.Pid)).Run()
	<-done
	if !res.ok && res.err == "" {
		res.err = "exited without an error line"
	}
	res.err = strings.ReplaceAll(res.err, "|", "/")
	res.capacity = strings.ReplaceAll(res.capacity, "|", "/")
	time.Sleep(time.Second) // let the driver release VRAM
	return res
}
