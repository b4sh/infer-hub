package failures

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"infer-hub/internal/proxy"
)

// Replay results of one attempt.
const (
	ResultOK      = "ok"       // tool call(s) with valid JSON arguments
	ResultMarkup  = "markup"   // raw tool markup again
	ResultNoCall  = "no-call"  // plain text answer
	ResultLength  = "length"   // output limit reached
	ResultBadArgs = "bad-args" // tool call with arguments that are not JSON
	ResultHTTP    = "http"     // HTTP or transport error
)

// DefaultReplayCount is the number of attempts of the replay subcommand and the UI command.
const DefaultReplayCount = 20

// ReplayOptions configure Replay.
type ReplayOptions struct {
	Count  int
	URL    string // OpenAI base URL, e.g. http://127.0.0.1:8080/v1
	Strict bool   // false: every function tool is sent with "strict": false
	Client *http.Client
}

// LoadRecord reads a record from a file path or, when target is an id, from dir.
func LoadRecord(target, dir string) (*Record, error) {
	file := target
	if _, err := os.Stat(file); err != nil {
		if !ValidID(target) {
			return nil, fmt.Errorf("no failure record %q", target)
		}
		file = filepath.Join(dir, target+".json")
	}
	b, err := os.ReadFile(file)
	if err != nil {
		return nil, fmt.Errorf("no failure record %q", target)
	}
	var r Record
	if err := json.Unmarshal(b, &r); err != nil {
		return nil, fmt.Errorf("%s: %v", file, err)
	}
	var top map[string]json.RawMessage
	if json.Unmarshal(r.Request, &top) != nil || top == nil {
		return nil, errors.New("the record has no JSON request to replay")
	}
	return &r, nil
}

// ReplayBody is the stored request without streaming. Without strict every function tool gets
// "strict": false (the stored body may carry the proxy's `strict: true`); send also adds
// proxy.NoStrictHeader so the proxy does not mark the tools again.
func ReplayBody(request json.RawMessage, strict bool) ([]byte, error) {
	var top map[string]json.RawMessage
	if err := json.Unmarshal(request, &top); err != nil || top == nil {
		return nil, errors.New("request is not a JSON object")
	}
	delete(top, "stream")
	delete(top, "stream_options")
	if !strict {
		var tools []map[string]json.RawMessage
		if json.Unmarshal(top["tools"], &tools) == nil {
			for _, t := range tools {
				var fn map[string]json.RawMessage
				if json.Unmarshal(t["function"], &fn) != nil || fn == nil {
					continue
				}
				fn["strict"] = json.RawMessage("false")
				t["function"] = encode(fn)
			}
			top["tools"] = encode(tools)
		}
	}
	return encode(top), nil
}

func encode(v any) json.RawMessage {
	var b bytes.Buffer
	enc := json.NewEncoder(&b)
	enc.SetEscapeHTML(false)
	enc.Encode(v) // values come from valid JSON
	return bytes.TrimRight(b.Bytes(), "\n")
}

// Classify sorts one non-streamed answer of ninfer or Basalt into a Result* with a short detail.
func Classify(status int, body []byte) (result, detail string) { return ClassifyFor("", status, body) }

// ClassifyFor is Classify for an answer of engine (its markers: proxy.Markers).
func ClassifyFor(engine string, status int, body []byte) (result, detail string) {
	if status != http.StatusOK {
		return ResultHTTP, fmt.Sprintf("HTTP %d: %s", status, firstRunes(string(body), 200))
	}
	var resp struct {
		Choices []struct {
			FinishReason string `json:"finish_reason"`
			Message      struct {
				Content   json.RawMessage `json:"content"`
				ToolCalls []struct {
					Function struct {
						Name      string `json:"name"`
						Arguments string `json:"arguments"`
					} `json:"function"`
				} `json:"tool_calls"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(body, &resp); err != nil {
		return ResultHTTP, "invalid JSON response: " + err.Error()
	}
	if len(resp.Choices) == 0 {
		return ResultNoCall, "no choices"
	}
	ch := resp.Choices[0]
	var content string
	json.Unmarshal(ch.Message.Content, &content)
	for _, m := range proxy.Markers(engine) {
		if i := strings.Index(content, m); i >= 0 {
			return ResultMarkup, firstRunes(content[i:], 200)
		}
	}
	if ch.FinishReason == "length" {
		return ResultLength, "output limit reached"
	}
	if len(ch.Message.ToolCalls) == 0 {
		return ResultNoCall, firstRunes(content, 200)
	}
	names := make([]string, 0, len(ch.Message.ToolCalls))
	for _, c := range ch.Message.ToolCalls {
		var v any
		if err := json.Unmarshal([]byte(c.Function.Arguments), &v); err != nil {
			return ResultBadArgs, c.Function.Name + ": " + err.Error()
		}
		names = append(names, c.Function.Name)
	}
	return ResultOK, strings.Join(names, ", ")
}

// Replay sends the record's request o.Count times and prints one line per attempt and a
// summary. It returns the counts per result and the exit code (1 when any markup came back).
func Replay(ctx context.Context, r *Record, o ReplayOptions, out io.Writer) (map[string]int, int, error) {
	body, err := ReplayBody(r.Request, o.Strict)
	if err != nil {
		return nil, 2, err
	}
	client := o.Client
	if client == nil {
		client = &http.Client{Transport: &http.Transport{Proxy: nil}}
	}
	if o.Count < 1 {
		o.Count = 1
	}
	base := strings.TrimRight(o.URL, "/")
	tool := "?"
	if r.ToolName != nil {
		tool = *r.ToolName
	}
	note := ""
	if !o.Strict {
		note = " without strict"
	}
	fmt.Fprintf(out, "replaying %s (%s, %s) %dx -> %s%s\n", r.ID, tool, r.Reason, o.Count, base, note)
	counts := map[string]int{}
	for i := 1; i <= o.Count; i++ {
		if ctx.Err() != nil {
			return counts, 2, ctx.Err()
		}
		t0 := time.Now()
		res, detail := send(ctx, client, base+"/chat/completions", body, o.Strict, r.Versions.Engine)
		counts[res]++
		detail = strings.Join(strings.Fields(detail), " ")
		fmt.Fprintf(out, "#%d %-8s %.1fs %s\n", i, res, time.Since(t0).Seconds(), firstRunes(detail, 160))
	}
	keys := make([]string, 0, len(counts))
	for k := range counts {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	parts := make([]string, len(keys))
	for i, k := range keys {
		parts[i] = fmt.Sprintf("%s %d/%d", k, counts[k], o.Count)
	}
	fmt.Fprintf(out, "summary: %s\n", strings.Join(parts, ", "))
	if counts[ResultMarkup] > 0 {
		return counts, 1, nil
	}
	return counts, 0, nil
}

// send replays body; the answer is classified with the markers of the record's engine.
func send(ctx context.Context, client *http.Client, url string, body []byte, strict bool, engine string) (string, string) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return ResultHTTP, err.Error()
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set(proxy.ReplayHeader, "1")
	if !strict {
		req.Header.Set(proxy.NoStrictHeader, "1")
	}
	resp, err := client.Do(req)
	if err != nil {
		return ResultHTTP, err.Error()
	}
	defer resp.Body.Close()
	b, err := io.ReadAll(resp.Body)
	if err != nil {
		return ResultHTTP, err.Error()
	}
	return ClassifyFor(engine, resp.StatusCode, b)
}

// ReplayCommand is the PowerShell command that replays a stored record through the proxy
// (a quoted exe path needs the call operator there).
func ReplayCommand(exe, file string, count int, url string) string {
	q := func(s string) string {
		if s == "" || strings.ContainsAny(s, " \t&()'`$;,{}@#") {
			return "'" + strings.ReplaceAll(s, "'", "''") + "'" // literal in PowerShell
		}
		return s
	}
	call := q(exe)
	if call != exe {
		call = "& " + call
	}
	return fmt.Sprintf("%s replay %s --count %d --url %s", call, q(file), count, q(url))
}
