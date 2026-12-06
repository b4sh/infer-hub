package testsrv

import (
	"encoding/json"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"
	"time"
)

func TestMain(m *testing.M) {
	MaybeRun()
	os.Exit(m.Run())
}

func writeIni(t *testing.T, text string) string {
	p := filepath.Join(t.TempDir(), "launch.ini")
	if err := os.WriteFile(p, []byte(text), 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

var listening = regexp.MustCompile(`listening on http://127\.0\.0\.1:\d+ \| model `)

func TestParseArgs(t *testing.T) {
	ini := writeIni(t, "; comment\nmodel = C:\\m.ninfer\nmax-context = 4096\nmodel-id = a\n")
	o, err := ParseArgs([]string{"--config", ini, "--max-context", "8192", "--structured-output", "--port=9"})
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]string{"model": `C:\m.ninfer`, "max-context": "8192", "model-id": "a", "structured-output": "true", "port": "9"}
	if len(o) != len(want) {
		t.Fatalf("got %v", o)
	}
	for k, v := range want {
		if o[k] != v {
			t.Fatalf("%s = %q, want %q (all %v)", k, o[k], v, o)
		}
	}
	if _, err := ParseArgs([]string{"--config", filepath.Join(t.TempDir(), "missing.ini")}); err == nil {
		t.Fatal("missing ini accepted")
	}
}

func TestReadyFromIniAndModels(t *testing.T) {
	port := FreePort(t)
	args := filepath.Join(t.TempDir(), "args.jsonl")
	ini := writeIni(t, "model-id = inkling-test\nmax-context = 86016\n")
	p := Start(t, []string{"--config", ini, "--host", "127.0.0.1", "--port", strconv.Itoa(port)}, "FAKE_ARGS_FILE="+args, "FAKE_REQUESTS=3")
	if !p.WaitFor(listening, 5*time.Second) {
		t.Fatalf("not ready:\n%s", p.Output())
	}
	out := p.Output()
	for _, s := range []string{"capacity | KV 86,016 tokens", "model inkling-test", "req#3 tool markup returned as text | malformed structure", "dspark accepted 50/100"} {
		if !strings.Contains(out, s) {
			t.Fatalf("missing %q in:\n%s", s, out)
		}
	}
	resp, err := http.Get("http://127.0.0.1:" + strconv.Itoa(port) + "/v1/models")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	var models struct {
		Data []struct {
			ID      string `json:"id"`
			Context int    `json:"context_length"`
			Meta    struct {
				NCtxTrain int `json:"n_ctx_train"`
			} `json:"meta"`
		} `json:"data"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&models); err != nil {
		t.Fatal(err)
	}
	if m := models.Data[0]; m.ID != "inkling-test" || m.Context != 86016 || m.Meta.NCtxTrain != 262144 {
		t.Fatalf("models %+v", models)
	}
	b, _ := os.ReadFile(args)
	var rec struct {
		Argv []string `json:"argv"`
		Ini  string   `json:"ini"`
	}
	if err := json.Unmarshal(b, &rec); err != nil {
		t.Fatalf("%v: %s", err, b)
	}
	if rec.Argv[0] != "--config" || !strings.Contains(rec.Ini, "max-context = 86016") {
		t.Fatalf("args record %+v", rec)
	}
}

func TestOOMAboveFit(t *testing.T) {
	p := Start(t, []string{"--max-context", "131072", "--port", strconv.Itoa(FreePort(t))}, "FAKE_FIT_CONTEXT=90112")
	if code := p.Exit(5 * time.Second); code != 1 {
		t.Fatalf("exit %d\n%s", code, p.Output())
	}
	if !strings.Contains(p.Output(), "1 sequence(s) of 131072 tokens need 3640 MiB") || !strings.Contains(p.Output(), "lower --max-concurrency or --max-context") {
		t.Fatalf("output:\n%s", p.Output())
	}
}

func TestFatalAndCrash(t *testing.T) {
	if code := Start(t, nil, "FAKE_MODE=fatal").Exit(5 * time.Second); code != 2 {
		t.Fatalf("fatal exit %d", code)
	}
	p := Start(t, []string{"--port", strconv.Itoa(FreePort(t))}, "FAKE_MODE=crash-after-ready")
	if code := p.Exit(5 * time.Second); code != 3 {
		t.Fatalf("crash exit %d\n%s", code, p.Output())
	}
	if !listening.MatchString(p.Output()) {
		t.Fatal("crash-after-ready never became ready")
	}
}

func TestHangNeverReady(t *testing.T) {
	p := Start(t, nil, "FAKE_MODE=hang")
	if p.WaitFor(listening, 300*time.Millisecond) || p.Exit(10*time.Millisecond) != -1 {
		t.Fatalf("hang mode ended or became ready:\n%s", p.Output())
	}
}

func TestChatMarkupJSONAndSSE(t *testing.T) {
	port := FreePort(t)
	p := Start(t, []string{"--port", strconv.Itoa(port)}, "FAKE_CHAT=markup")
	if !p.WaitFor(listening, 5*time.Second) {
		t.Fatalf("not ready:\n%s", p.Output())
	}
	url := "http://127.0.0.1:" + strconv.Itoa(port) + "/v1/chat/completions"
	post := func(body string) (string, string) {
		resp, err := http.Post(url, "application/json", strings.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		b, _ := io.ReadAll(resp.Body)
		return resp.Header.Get("content-type"), string(b)
	}
	ct, body := post(`{"messages":[]}`)
	var ans struct {
		Choices []struct {
			Message struct{ Content string } `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal([]byte(body), &ans); err != nil || ans.Choices[0].Message.Content != Markup || !strings.HasPrefix(ct, "application/json") {
		t.Fatalf("json answer %q %q %v", ct, body, err)
	}
	ct, body = post(`{"stream":true,"messages":[]}`)
	if ct != "text/event-stream" || strings.Count(body, "data: ") != 4 || !strings.HasSuffix(body, "data: [DONE]\n\n") {
		t.Fatalf("sse answer %q %q", ct, body)
	}
	var joined strings.Builder
	for _, line := range strings.Split(body, "\n") {
		var c struct {
			Choices []struct {
				Delta struct{ Content string } `json:"delta"`
			} `json:"choices"`
		}
		if json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &c) == nil && len(c.Choices) > 0 {
			joined.WriteString(c.Choices[0].Delta.Content)
		}
	}
	if joined.String() != Markup {
		t.Fatalf("sse content %q", joined.String())
	}
	if n := strings.Count(p.Output(), "tool markup returned as text | malformed structure"); n != 2 {
		t.Fatalf("%d warnings:\n%s", n, p.Output())
	}
}

// Chat request lines carry a drafter acceptance figure only when --spec is on.
func TestChatRequestLineSpec(t *testing.T) {
	for _, tc := range []struct {
		spec string
		want bool
	}{{"none", false}, {"dspark", true}} {
		port := FreePort(t)
		p := Start(t, []string{"--port", strconv.Itoa(port), "--spec", tc.spec})
		if !p.WaitFor(listening, 5*time.Second) {
			t.Fatalf("not ready:\n%s", p.Output())
		}
		resp, err := http.Post("http://127.0.0.1:"+strconv.Itoa(port)+"/v1/chat/completions", "application/json", strings.NewReader(`{"messages":[]}`))
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		done := regexp.MustCompile(`req#\d+ done .*decode \d+\.0 tok/s`)
		if !p.WaitFor(done, 5*time.Second) {
			t.Fatalf("no request line:\n%s", p.Output())
		}
		if got := regexp.MustCompile(`req#\d+ done .*\| dspark accepted 57/100 \(57\.0%\)`).MatchString(p.Output()); got != tc.want {
			t.Fatalf("spec %s: acceptance in line = %v:\n%s", tc.spec, got, p.Output())
		}
	}
}

func TestCommas(t *testing.T) {
	for in, want := range map[int]string{0: "0", 999: "999", 1000: "1,000", 86016: "86,016", 1048576: "1,048,576"} {
		if got := commas(in); got != want {
			t.Fatalf("commas(%d) = %q", in, got)
		}
	}
}
