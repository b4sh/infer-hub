package failures

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
	"time"

	"infer-hub/internal/proxy"
)

const (
	M = proxy.Marker
	E = EndMarker
)

func jsonResp(content, finish string) []byte {
	b, _ := json.Marshal(map[string]any{"choices": []any{map[string]any{"index": 0,
		"message": map[string]any{"role": "assistant", "content": content}, "finish_reason": finish}}})
	return b
}

func TestAnalyzeMarkupUnescapedQuote(t *testing.T) {
	a := AnalyzeMarkup(`text ` + M + `{"name":"shell","args":{"command":"$c -replace "rn", "n""}}` + E + ` tail`)
	if a == nil || a.ToolName == nil || *a.ToolName != "shell" || !a.EndMarker {
		t.Fatalf("%+v", a)
	}
	if !strings.HasPrefix(a.Markup, M) || !strings.HasSuffix(a.Markup, E) {
		t.Fatal(a.Markup)
	}
	je := a.JSONError
	if je == nil || !strings.Contains(je.Message, "invalid character") {
		t.Fatalf("%+v", je)
	}
	if !strings.HasSuffix(je.Before, `-replace "`) || !strings.HasPrefix(je.After, "rn") {
		t.Fatalf("before %q after %q", je.Before, je.After)
	}
	if !regexp.MustCompile(`^[0-9a-f]{2}( [0-9a-f]{2})+$`).MatchString(je.Hex) {
		t.Fatal(je.Hex)
	}
}

func TestAnalyzeMarkupCharsAndTruncation(t *testing.T) {
	a := AnalyzeMarkup(M + `{"name":"shell","args":{"command":"-replace ` + "\uFFFD" + `5, §5"}}` + E)
	if a.ReplacementChars != 1 || a.JSONError != nil {
		t.Fatalf("%+v", a)
	}
	b := AnalyzeMarkup(M + `{"name":"shell","args":{"command":"a` + "\x01" + `b"}}` + E)
	if b.ControlChars != 1 || b.JSONError == nil || !strings.Contains(b.JSONError.Message, `'\x01' in string`) {
		t.Fatalf("%+v %+v", b, b.JSONError)
	}
	if !strings.HasSuffix(b.JSONError.Before, `"a`) {
		t.Fatalf("before %q", b.JSONError.Before)
	}
	c := AnalyzeMarkup(M + `{"name":"write","args":{"content":"abc`)
	if c.EndMarker || c.JSONError == nil || !strings.Contains(c.JSONError.Message, "unexpected end") {
		t.Fatalf("%+v", c)
	}
	if c.JSONError.Offset != len(`{"name":"write","args":{"content":"abc`) || c.JSONError.After != "" {
		t.Fatalf("%+v", c.JSONError)
	}
	// multi-byte text before the error is cut on rune boundaries
	d := AnalyzeMarkup(M + `{"name":"q","args":{"q":"` + strings.Repeat("ż", 70) + `"x"}}` + E)
	if !strings.HasSuffix(d.JSONError.Before, `ż"`) || !strings.HasPrefix(d.JSONError.Before, "ż") {
		t.Fatalf("before %q", d.JSONError.Before)
	}
	if AnalyzeMarkup("no markup") != nil {
		t.Fatal("markup found")
	}
}

func TestExtractChoice(t *testing.T) {
	ch := ExtractChoice(jsonResp("hi", "length"), "application/json")
	if ch.Content != "hi" || ch.FinishReason == nil || *ch.FinishReason != "length" || ch.ToolCalls != 0 {
		t.Fatalf("%+v", ch)
	}
	var sse strings.Builder
	for _, c := range []string{"a", M + `{"n`, `ame":"x"}` + E} {
		b, _ := json.Marshal(map[string]any{"choices": []any{map[string]any{"index": 0, "delta": map[string]any{"content": c}}}})
		fmt.Fprintf(&sse, "data: %s\r\n\r\n", b)
	}
	sse.WriteString(`data: {"choices":[{"index":1,"delta":{"content":"other"}}]}` + "\n\n")
	sse.WriteString(`data: {"choices":[{"index":0,"delta":{"tool_calls":[{"function":{"name":"t"}}]}}]}` + "\n\n")
	sse.WriteString(`data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}` + "\n\ndata: [DONE]\n\n")
	ch = ExtractChoice([]byte(sse.String()), "text/event-stream; charset=utf-8")
	if ch.Content != "a"+M+`{"name":"x"}`+E || *ch.FinishReason != "stop" || ch.ToolCalls != 1 {
		t.Fatalf("%+v", ch)
	}
	if ch := ExtractChoice([]byte(`{"choices":[{"mess`), "application/json"); ch.Content != `{"choices":[{"mess` {
		t.Fatal(ch.Content)
	}
	// real captures from v1
	b, _ := os.ReadFile("../proxy/testdata/resp-toolmarkup.json")
	if ch := ExtractChoice(b, "application/json"); !strings.HasPrefix(ch.Content, M) {
		t.Fatal(ch.Content)
	}
	b, _ = os.ReadFile("../proxy/testdata/resp-toolcall-stream.sse")
	if ch := ExtractChoice(b, "text/event-stream"); ch.ToolCalls != 1 || ch.FinishReason == nil {
		t.Fatalf("%+v", ch)
	}
}

func TestPickWarnings(t *testing.T) {
	t0 := time.Date(2026, 12, 2, 10, 0, 0, 0, time.UTC)
	ws := []Warning{{At: t0.Add(-time.Second), Line: "before"}, {At: t0.Add(500 * time.Millisecond), Line: "during"},
		{At: t0.Add(2500 * time.Millisecond), Line: "slack"}, {At: t0.Add(9 * time.Second), Line: "later"}}
	got := PickWarnings(ws, t0, t0.Add(time.Second))
	if len(got) != 2 || got[0].Line != "during" || got[1].Line != "slack" {
		t.Fatalf("%+v", got)
	}
}

func TestIDs(t *testing.T) {
	id := MakeID(time.Date(2026, 12, 2, 10, 11, 12, 345e6, time.FixedZone("x", 3600)), 7)
	if id != "2026-12-02T09-11-12-345Z-7" || !ValidID(id) {
		t.Fatal(id)
	}
	for _, bad := range []string{"", "..", `..\x`, "2026-12-02T09-11-12-345Z-7/../a", "2026-12-02T09-11-12-345Z-x", "a.json"} {
		if ValidID(bad) {
			t.Errorf("%q valid", bad)
		}
	}
	s := NewStore(t.TempDir(), 5)
	if s.Path("../x") != "" {
		t.Fatal("path for bad id")
	}
	if _, err := s.Get("../../settings"); err != ErrNotFound {
		t.Fatal(err)
	}
	if err := s.Delete(`..\settings`); err != ErrNotFound {
		t.Fatal(err)
	}
}

func sentBody() []byte {
	b, _ := json.Marshal(map[string]any{"stream": false, "messages": []any{map[string]any{"role": "user", "content": "<x>"}},
		"tools": []any{
			map[string]any{"type": "function", "function": map[string]any{"name": "shell", "strict": true, "parameters": map[string]any{}}},
			map[string]any{"type": "function", "function": map[string]any{"name": "read", "strict": false, "parameters": map[string]any{}}},
			map[string]any{"type": "function", "function": map[string]any{"name": "ls", "parameters": map[string]any{}}},
		}})
	return b
}

func TestBuildRecord(t *testing.T) {
	t0 := time.Date(2026, 12, 2, 10, 0, 0, 0, time.UTC)
	resp := jsonResp(M+`{"name":"shell","args":{"command":"a"b"}}`+E, "stop")
	c := &proxy.Capture{StartedAt: t0, EndedAt: t0.Add(time.Second), URL: "/v1/chat/completions", SentBody: sentBody(),
		Status: 200, ContentType: "application/json", Response: resp, ResponseBytes: int64(len(resp)),
		StrictMarked: 1, StrictRetry: true, StrictError: "bad strict"}
	r := Build(c, Context{ProxyID: 7, ProfileID: "p1", Ini: "model = x\n", Args: []string{"ninfer-serve.exe", "--config", "x.ini"},
		Versions: Versions{Runner: "1.0", Ninfer: "0.9"},
		Warnings: []Warning{{At: t0, Line: "WARN  req#3 tool markup returned as text | malformed structure", Reason: "malformed structure"}}})
	if r.ID != "2026-12-02T10-00-01-000Z-7" || r.Reason != "malformed structure" || r.ToolName == nil || *r.ToolName != "shell" {
		t.Fatalf("%+v", r)
	}
	if r.Stream || r.RequestText != nil || !bytes.Equal(r.Request, sentBody()) {
		t.Fatalf("request %s", r.Request)
	}
	if r.Strict.Marked != 1 || !r.Strict.Retried || r.Strict.Error != "bad strict" ||
		strings.Join(r.Strict.ToolsNotStrict, ",") != "read,ls" {
		t.Fatalf("%+v", r.Strict)
	}
	if !r.Response.ValidUTF8 || r.Response.Base64 != "" || r.Response.Text != string(resp) || r.Response.Bytes != int64(len(resp)) {
		t.Fatalf("%+v", r.Response)
	}
	if r.Analysis == nil || r.Analysis.JSONError == nil || len(r.ServerWarnings) != 1 || r.ProfileID != "p1" || r.Ini == "" || len(r.Args) != 3 {
		t.Fatalf("%+v", r)
	}

	// invalid UTF-8 in the response: base64 kept; no warning -> reason from the JSON error
	bad := append(jsonResp(M+`{"name":"x","args":{"a":"`, "stop")[:0:0], []byte(`{"choices":[{"index":0,"message":{"content":"`+
		strings.ReplaceAll(M, `"`, `\"`)+`{\"name\":\"x\",\"args\":{\"a\":\"`)...)
	bad = append(bad, 0xff, 0xfe)
	bad = append(bad, []byte(`\"}}"},"finish_reason":"stop"}]}`)...)
	r2 := Build(&proxy.Capture{EndedAt: t0, SentBody: []byte("not json"), Status: 200, ContentType: "application/json", Response: bad}, Context{})
	if r2.Response.ValidUTF8 || r2.Response.Base64 == "" || r2.Request != nil || r2.RequestText == nil || *r2.RequestText != "not json" {
		t.Fatalf("%+v", r2)
	}
	if r2.Analysis == nil || r2.Analysis.ReplacementChars != 2 || r2.Reason != "tool markup returned as text" {
		t.Fatalf("%+v %+v", r2.Analysis, r2.Reason) // valid JSON after decoding: no JSON error
	}
	r3 := Build(&proxy.Capture{EndedAt: t0, Response: jsonResp(M+`{"name":"x"`, "length"), ContentType: "application/json"}, Context{})
	if r3.Reason != "output limit" {
		t.Fatal(r3.Reason)
	}
	r4 := Build(&proxy.Capture{EndedAt: t0, Response: jsonResp(M+`{"name":"x"`, "stop"), ContentType: "application/json"}, Context{})
	if !strings.Contains(r4.Reason, "unexpected end") {
		t.Fatal(r4.Reason)
	}
}

func rec(at time.Time, n uint64, tool string) *Record {
	return Build(&proxy.Capture{EndedAt: at, SentBody: sentBody(), Status: 200, ContentType: "application/json",
		Response: jsonResp(M+`{"name":"`+tool+`","args":{}}`+E, "stop")}, Context{ProxyID: n})
}

func TestStoreRetention(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "failures")
	s := NewStore(dir, 3)
	if l, err := s.List(); err != nil || len(l) != 0 {
		t.Fatal(l, err)
	}
	t0 := time.Date(2026, 12, 2, 10, 0, 0, 0, time.UTC)
	for i := 1; i <= 4; i++ {
		if err := s.Save(rec(t0.Add(time.Duration(i)*time.Second), uint64(i), fmt.Sprintf("t%d", i))); err != nil {
			t.Fatal(err)
		}
	}
	os.WriteFile(filepath.Join(dir, "notes.txt"), []byte("x"), 0o644) // ignored
	l, err := s.List()
	if err != nil || len(l) != 3 || *l[0].ToolName != "t4" || *l[2].ToolName != "t2" {
		t.Fatalf("%+v %v", l, err)
	}
	r, err := s.Get(l[0].ID)
	var compact bytes.Buffer
	if err == nil {
		json.Compact(&compact, r.Request)
	}
	if err != nil || *r.ToolName != "t4" || !bytes.Equal(compact.Bytes(), sentBody()) {
		t.Fatal(r, err)
	}
	raw, _ := s.Raw(l[0].ID)
	if !bytes.Contains(raw, []byte(`"markup": "`+M)) { // no HTML escaping
		t.Fatal("record is HTML-escaped")
	}
	if err := s.Delete(l[0].ID); err != nil {
		t.Fatal(err)
	}
	if err := s.Delete(l[0].ID); err != ErrNotFound {
		t.Fatal(err)
	}
	s.SetKeep(1)
	s.Save(rec(t0.Add(time.Minute), 9, "t9"))
	if l, _ := s.List(); len(l) != 1 || *l[0].ToolName != "t9" {
		t.Fatalf("%+v", l)
	}
	ents, _ := os.ReadDir(dir)
	for _, e := range ents {
		if strings.HasSuffix(e.Name(), ".tmp") {
			t.Fatal("temp file left: " + e.Name())
		}
	}
	if err := s.Save(&Record{ID: "../evil"}); err == nil {
		t.Fatal("bad id saved")
	}
}

func TestReplayBody(t *testing.T) {
	req := json.RawMessage(`{"stream":true,"stream_options":{"include_usage":true},"model":"m",` +
		`"tools":[{"type":"function","function":{"name":"a","strict":true}},{"type":"function","function":{"name":"b"}}]}`)
	b, err := ReplayBody(req, true)
	if err != nil || strings.Contains(string(b), "stream") || !strings.Contains(string(b), `"strict":true`) {
		t.Fatalf("%s %v", b, err)
	}
	b, _ = ReplayBody(req, false)
	if strings.Contains(string(b), `"strict":true`) || strings.Count(string(b), `"strict":false`) != 2 {
		t.Fatalf("%s", b)
	}
	if _, err := ReplayBody(json.RawMessage(`[1]`), true); err == nil {
		t.Fatal("array accepted")
	}
}

func TestClassify(t *testing.T) {
	call := func(args string) []byte {
		b, _ := json.Marshal(map[string]any{"choices": []any{map[string]any{"finish_reason": "tool_calls", "message": map[string]any{
			"content": "", "tool_calls": []any{map[string]any{"function": map[string]any{"name": "shell", "arguments": args}}}}}}})
		return b
	}
	for _, c := range []struct {
		status int
		body   []byte
		want   string
	}{
		{200, call(`{"command":"ls"}`), ResultOK},
		{200, call(`{"command":`), ResultBadArgs},
		{200, jsonResp(M+`{}`, "stop"), ResultMarkup},
		{200, jsonResp("thinking...", "length"), ResultLength},
		{200, jsonResp("plain answer", "stop"), ResultNoCall},
		{200, []byte("oops"), ResultHTTP},
		{500, []byte(`{"error":"x"}`), ResultHTTP},
	} {
		if got, d := Classify(c.status, c.body); got != c.want {
			t.Errorf("%s: got %s (%s), want %s", c.body, got, d, c.want)
		}
	}
}

func TestReplayAgainstServer(t *testing.T) {
	var n int
	var seen []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		seen = append(seen, r.URL.Path+" "+r.Header.Get(proxy.ReplayHeader)+r.Header.Get(proxy.NoStrictHeader)+" "+string(b))
		n++
		if n == 2 {
			w.Write(jsonResp(M+`{"name":"shell"}`, "stop"))
			return
		}
		w.Write(jsonResp("hi", "stop"))
	}))
	defer srv.Close()
	dir := t.TempDir()
	s := NewStore(dir, 10)
	r := rec(time.Now(), 1, "shell")
	r.Request = json.RawMessage(`{"stream":true,"messages":[]}`)
	s.Save(r)

	loaded, err := LoadRecord(r.ID, dir) // by id
	if err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	counts, code, err := Replay(context.Background(), loaded, ReplayOptions{Count: 3, URL: srv.URL + "/v1/", Strict: true}, &out)
	if err != nil || code != 1 || counts[ResultMarkup] != 1 || counts[ResultNoCall] != 2 {
		t.Fatalf("%v %d %v\n%s", counts, code, err, out.String())
	}
	if len(seen) != 3 || seen[0] != `/v1/chat/completions 1 {"messages":[]}` {
		t.Fatalf("%q", seen)
	}
	o := out.String()
	for _, s := range []string{"replaying " + r.ID + " (shell,", "#2 markup", "summary: markup 1/3, no-call 2/3"} {
		if !strings.Contains(o, s) {
			t.Errorf("missing %q in\n%s", s, o)
		}
	}
	// without strict: the no-strict header goes along so the proxy leaves the tools alone
	seen = nil
	Replay(context.Background(), loaded, ReplayOptions{Count: 1, URL: srv.URL + "/v1", Strict: false}, io.Discard)
	if len(seen) != 1 || !strings.HasPrefix(seen[0], "/v1/chat/completions 11 ") {
		t.Fatalf("%q", seen)
	}
	if _, err := LoadRecord(s.Path(r.ID), "elsewhere"); err != nil { // by file
		t.Fatal(err)
	}
	if _, err := LoadRecord("nope", dir); err == nil {
		t.Fatal("unknown record loaded")
	}
	// transport error -> http, exit 0
	srv.Close()
	_, code, _ = Replay(context.Background(), loaded, ReplayOptions{Count: 1, URL: srv.URL + "/v1"}, io.Discard)
	if code != 0 {
		t.Fatal(code)
	}
}

func TestReplayCommand(t *testing.T) {
	if c := ReplayCommand(`C:\bin\nr.exe`, `C:\cfg\failures\x.json`, 20, "http://127.0.0.1:8080/v1"); c !=
		`C:\bin\nr.exe replay C:\cfg\failures\x.json --count 20 --url http://127.0.0.1:8080/v1` {
		t.Fatal(c)
	}
	if c := ReplayCommand(`C:\Program Files\nr.exe`, `C:\Users\O'Neil\x.json`, 5, "u"); c !=
		`& 'C:\Program Files\nr.exe' replay 'C:\Users\O''Neil\x.json' --count 5 --url u` {
		t.Fatal(c)
	}
}
