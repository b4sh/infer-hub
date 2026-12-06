//go:build e2e

package launch

// Stage 20.5: decode / prefill speed of Qwen4 on the real GPU for several option sets. Each set
// starts the server, sends the same short prompts (decode) and one long prompt (~32K tokens,
// prefill), and reads tok/s from the server's "req#N done" lines. Startup lines about experts
// (pinned vs read from the file) are printed for each set. Needs env NINFER_SERVE, NINFER_MODELS;
// optional NINFER_QWEN4_MODEL / NINFER_QWEN4_TABLE (as TestRealQwen4), NINFER_QWEN4_ONLY
// (comma-separated set names), NINFER_QWEN4_EXTRA (JSON {"name": {options on top of the
// reference set, null = left out}}), NINFER_QWEN4_LONG=0 (skip the long prompt),
// NINFER_QWEN4_RUNS (short prompts per set, default 3). No other ninfer-serve may be running.
//
//	go test -tags e2e -run TestRealQwen4Speed -v -timeout 300m ./internal/launch/

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"
)

type speedSet struct {
	name string
	opts map[string]any // on top of the reference set; nil value = left out
}

type speedResult struct {
	ok       bool
	err      string
	capacity string
	decode   []float64 // short prompts
	shortOut []int
	spec     []string
	prefill  float64 // long prompt
	longDec  float64
	longIn   int
	experts  []string
}

func TestRealQwen4Speed(t *testing.T) {
	serve, modelsDir := os.Getenv("NINFER_SERVE"), os.Getenv("NINFER_MODELS")
	if serve == "" || modelsDir == "" {
		t.Skip("set NINFER_SERVE and NINFER_MODELS")
	}
	env := func(k, def string) string {
		if v := os.Getenv(k); v != "" {
			return v
		}
		return def
	}
	model := filepath.Join(modelsDir, env("NINFER_QWEN4_MODEL", "Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer"))
	table := filepath.Join(modelsDir, env("NINFER_QWEN4_TABLE", "Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer"))
	runs, _ := strconv.Atoi(env("NINFER_QWEN4_RUNS", "3"))
	long := env("NINFER_QWEN4_LONG", "1") != "0"

	reference := map[string]any{
		"ngram-table": table, "model-id": "qwen4", "expert-residency": "host",
		"vision": true, "vision-residency": "resident", "max-context": 118784,
	}
	o := func(kv ...any) map[string]any {
		m := map[string]any{}
		for i := 0; i < len(kv); i += 2 {
			m[kv[i].(string)] = kv[i+1]
		}
		return m
	}
	sets := []speedSet{
		{"reference", nil},
		{"cuda-graph", o("cuda-graph", true)},
		{"mtp3", o("spec", "mtp", "draft-tokens", 3)},
		{"mtp2", o("spec", "mtp", "draft-tokens", 2)},
		{"no-vision", o("vision", nil, "vision-residency", nil)},
		{"route-bias-0.05", o("expert-route-bias", 0.05)},
		{"ngram-ram-2048", o("ngram-ram-mib", 2048)},
		{"int8-118784", o("kv-dtype", "int8")},
		{"int8-262144", o("kv-dtype", "int8", "max-context", 262144)},
		{"user-profile", o("vision", nil, "vision-residency", nil, "cuda-graph", true, "spec", "mtp", "draft-tokens", 3,
			"expert-cache-mib", "auto", "kv-dtype", "rk8v4", "max-context", 131072, "ngram-ram-mib", 2048)},
	}
	if x := os.Getenv("NINFER_QWEN4_EXTRA"); x != "" {
		var extra map[string]map[string]any
		if err := json.Unmarshal([]byte(x), &extra); err != nil {
			t.Fatalf("NINFER_QWEN4_EXTRA: %v", err)
		}
		names := make([]string, 0, len(extra))
		for n := range extra {
			names = append(names, n)
		}
		sort.Strings(names)
		for _, n := range names {
			sets = append(sets, speedSet{n, extra[n]})
		}
	}
	only := map[string]bool{}
	for _, n := range strings.Split(os.Getenv("NINFER_QWEN4_ONLY"), ",") {
		if n = strings.TrimSpace(n); n != "" {
			only[n] = true
		}
	}

	longPrompt := ""
	if long {
		longPrompt = buildLongPrompt(120_000)
	}
	shorts := []string{
		"Write a Go function that parses an INI file into map[string]map[string]string, with comments and tests. Explain the design briefly.",
		"Explain how a B-tree insert works, step by step, with a small worked example.",
		"Write a short story (about 400 words) about a lighthouse keeper who finds a radio.",
	}

	var tbl strings.Builder
	fmt.Fprintf(&tbl, "\n| set | decode tok/s (short) | spec | prefill tok/s (long, prompt) | decode tok/s (long) | capacity |\n|---|---|---|---|---|---|\n")
	for _, s := range sets {
		if len(only) > 0 && !only[s.name] {
			continue
		}
		opts := map[string]any{}
		for k, v := range reference {
			opts[k] = v
		}
		for k, v := range s.opts {
			if v == nil {
				delete(opts, k)
			} else {
				opts[k] = v
			}
		}
		r := runSpeed(t, serve, model, opts, shorts, runs, longPrompt)
		var row string
		if !r.ok {
			row = fmt.Sprintf("| %s | failed: %s | | | | |\n", s.name, r.err)
		} else {
			spec := ""
			if len(r.spec) > 0 {
				spec = r.spec[len(r.spec)-1]
			}
			longCol := fmt.Sprintf("%.0f (%d tok)", r.prefill, r.longIn)
			if r.err != "" {
				longCol = r.err
			}
			row = fmt.Sprintf("| %s | %s (median %.1f; out %v) | %s | %s | %.1f | %s |\n",
				s.name, fmtList(r.decode), median(r.decode), r.shortOut, spec, longCol, r.longDec, r.capacity)
		}
		t.Logf("%s options %s", s.name, compactOpts(opts, table))
		t.Logf("%s experts:\n  %s", s.name, strings.Join(r.experts, "\n  "))
		t.Log(strings.TrimSpace(row))
		tbl.WriteString(row)
	}
	t.Log(tbl.String())
}

func compactOpts(o map[string]any, table string) string {
	keys := make([]string, 0, len(o))
	for k := range o {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	var parts []string
	for _, k := range keys {
		v := fmt.Sprint(o[k])
		if v == table {
			v = "<table>"
		}
		parts = append(parts, k+"="+v)
	}
	return strings.Join(parts, " ")
}

func fmtList(l []float64) string {
	s := make([]string, len(l))
	for i, v := range l {
		s[i] = strconv.FormatFloat(v, 'f', 1, 64)
	}
	return strings.Join(s, ", ")
}

func median(l []float64) float64 {
	if len(l) == 0 {
		return 0
	}
	c := append([]float64(nil), l...)
	sort.Float64s(c)
	if len(c)%2 == 1 {
		return c[len(c)/2]
	}
	return (c[len(c)/2-1] + c[len(c)/2]) / 2
}

// buildLongPrompt concatenates the repo's Go sources (~chars characters) with a question.
func buildLongPrompt(chars int) string {
	var b strings.Builder
	b.WriteString("Below is the source code of a Go program. Read it, then answer the question at the end.\n\n")
	root := filepath.Join("..", "..")
	filepath.WalkDir(root, func(p string, d os.DirEntry, err error) error {
		if err != nil || b.Len() >= chars {
			return filepath.SkipDir
		}
		if d.IsDir() && (d.Name() == "dist" || d.Name() == ".git" || d.Name() == "web") {
			return filepath.SkipDir
		}
		if !d.IsDir() && strings.HasSuffix(p, ".go") && !strings.HasSuffix(p, "_test.go") {
			data, err := os.ReadFile(p)
			if err == nil {
				fmt.Fprintf(&b, "=== %s ===\n%s\n", filepath.ToSlash(p), data)
			}
		}
		return nil
	})
	b.WriteString("\nQuestion: describe the architecture of this program: the packages, what each does and how they work together. About 300 words.")
	return b.String()
}

// The server's per-request line; numbers may have thousands separators ("prompt 35,123").
var (
	reqDone  = regexp.MustCompile(`req#\d+ done \|.*\| prompt ([\d,]+) \| output ([\d,]+) \|.*\| prefill ([\d.,]+)(k?) tok/s \| decode ([\d.,]+)(k?) tok/s(?: \| (.*))?$`)
	expertRe = regexp.MustCompile(`(?i)expert|pinned|capacity|graph|ngram`)
)

func num(s string) float64 {
	v, _ := strconv.ParseFloat(strings.ReplaceAll(s, ",", ""), 64)
	return v
}

func kval(n, k string) float64 {
	v := num(n)
	if k == "k" {
		v *= 1000
	}
	return v
}

// runSpeed starts the server with opts, sends the prompts and reads the speeds from its log.
func runSpeed(t *testing.T, serve, model string, opts map[string]any, shorts []string, runs int, long string) speedResult {
	t.Helper()
	ini := filepath.Join(t.TempDir(), "qwen4.ini")
	if err := os.WriteFile(ini, []byte(rawIni(model, opts)), 0o644); err != nil {
		t.Fatal(err)
	}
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
	var (
		mu    sync.Mutex
		res   speedResult
		done  = make(chan struct{})
		ready = make(chan struct{}, 1)
		reqs  = make(chan []string, 16)
	)
	go func() {
		defer close(done)
		sc := bufio.NewScanner(pr)
		sc.Buffer(make([]byte, 64*1024), 1024*1024)
		for sc.Scan() {
			line := sc.Text()
			msg := line
			if i := strings.Index(line, "  "); i > 0 {
				msg = strings.TrimSpace(line[i:])
			}
			mu.Lock()
			switch {
			case strings.Contains(line, "listening on http://"):
				select {
				case ready <- struct{}{}:
				default:
				}
			case strings.Contains(line, "INFO  capacity |"):
				res.capacity = strings.ReplaceAll(strings.TrimSpace(strings.TrimPrefix(msg, "INFO  capacity |")), "|", "/")
			case reqDone.MatchString(line):
				reqs <- reqDone.FindStringSubmatch(line)
			case res.err == "" && strings.HasPrefix(line, "ninfer-serve: ") && !strings.Contains(line, "backend"):
				res.err = line
			case res.err == "" && strings.Contains(line, "ERROR"):
				res.err = msg
			}
			if expertRe.MatchString(line) && !strings.Contains(line, "req#") && !strings.Contains(line, "throughput |") && len(res.experts) < 40 {
				res.experts = append(res.experts, msg)
			}
			mu.Unlock()
		}
	}()
	stop := func() {
		exec.Command("taskkill", "/T", "/F", "/PID", strconv.Itoa(cmd.Process.Pid)).Run()
		<-done
		time.Sleep(2 * time.Second) // let the driver release VRAM
	}
	select {
	case <-ready:
	case <-done:
		stop()
		if res.err == "" {
			res.err = "exited"
		}
		return res
	case <-time.After(startTimeout()):
		stop()
		res.err = "start timeout"
		return res
	}
	url := fmt.Sprintf("http://127.0.0.1:%d/v1/chat/completions", port)
	ask := func(prompt string, maxTok int) ([]string, error) {
		body, _ := json.Marshal(map[string]any{
			"model": "qwen4", "max_tokens": maxTok, "stream": false,
			"messages": []map[string]any{{"role": "user", "content": prompt}},
		})
		c := &http.Client{Timeout: 20 * time.Minute}
		resp, err := c.Post(url, "application/json", bytes.NewReader(body))
		if err != nil {
			return nil, err
		}
		io.Copy(io.Discard, resp.Body)
		resp.Body.Close()
		if resp.StatusCode != 200 {
			return nil, fmt.Errorf("HTTP %d", resp.StatusCode)
		}
		select {
		case m := <-reqs:
			return m, nil
		case <-time.After(10 * time.Second):
			return nil, fmt.Errorf("no req done line")
		}
	}
	// warm-up (first request pays one-off costs), not counted
	if _, err := ask("Say hello.", 16); err != nil {
		stop()
		res.err = "warm-up: " + err.Error()
		return res
	}
	res.ok = true
	for i := 0; i < runs; i++ {
		m, err := ask(shorts[i%len(shorts)], 512)
		if err != nil {
			res.err = err.Error()
			res.ok = false
			break
		}
		res.decode = append(res.decode, kval(m[5], m[6]))
		res.shortOut = append(res.shortOut, int(num(m[2])))
		if m[7] != "" {
			res.spec = append(res.spec, m[7])
		}
	}
	if res.ok && long != "" {
		if m, err := ask(long, 400); err != nil {
			res.err = "long: " + err.Error()
		} else {
			res.longIn = int(num(m[1]))
			res.prefill = kval(m[3], m[4])
			res.longDec = kval(m[5], m[6])
		}
	}
	stop()
	return res
}
