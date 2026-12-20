// Package failures keeps tool-failure records: chat requests whose answer came back as raw tool
// markup. A record holds the request as sent upstream, the raw response, an analysis of the
// broken tool JSON and the server warnings logged meanwhile, so the cause can be found and the
// request replayed. Records live in <config>/failures/<id>.json; the newest `keep` are kept.
package failures

import (
	"bytes"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"infer-hub/internal/proxy"
)

// EndMarker closes the raw tool markup.
const EndMarker = "<|end_message|>"

// WarnSlack is how long after the end of a request a server WARN line still belongs to it.
const WarnSlack = 2 * time.Second

var idRE = regexp.MustCompile(`^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9-]+Z-[0-9]+$`)

// ValidID tells whether id has the record id format (no path separators, no dots).
func ValidID(id string) bool { return idRE.MatchString(id) }

// MakeID builds a record id from the end time and the proxy request number.
func MakeID(at time.Time, proxyID uint64) string {
	ts := at.UTC().Format("2006-01-02T15:04:05.000Z")
	return strings.NewReplacer(":", "-", ".", "-").Replace(ts) + "-" + strconv.FormatUint(proxyID, 10)
}

// Record is one stored failure (same content as v1).
type Record struct {
	ID              string          `json:"id"`
	At              time.Time       `json:"at"`
	StartedAt       time.Time       `json:"startedAt"`
	Reason          string          `json:"reason"`
	ToolName        *string         `json:"toolName"`
	Request         json.RawMessage `json:"request"`     // body as sent upstream (JSON); null when not JSON
	RequestText     *string         `json:"requestText"` // body when it is not JSON
	URL             string          `json:"url"`
	Stream          bool            `json:"stream"`
	Strict          StrictInfo      `json:"strict"`
	Response        Response        `json:"response"`
	FinishReason    *string         `json:"finishReason"`
	ToolCallsParsed int             `json:"toolCallsParsed"`
	Analysis        *Analysis       `json:"analysis"`
	ServerWarnings  []string        `json:"serverWarnings"`
	ProfileID       string          `json:"profileId"`
	Ini             string          `json:"ini"`  // effective launch file
	Args            []string        `json:"args"` // ninfer-serve argv
	Versions        Versions        `json:"versions"`
}

type StrictInfo struct {
	Marked         int      `json:"marked"`
	Retried        bool     `json:"retried"`
	Error          string   `json:"error,omitempty"`
	ToolsNotStrict []string `json:"toolsNotStrict"`
}

type Response struct {
	Status      int    `json:"status"`
	ContentType string `json:"contentType"`
	Bytes       int64  `json:"bytes"`
	Truncated   bool   `json:"truncated"`
	ValidUTF8   bool   `json:"validUtf8"`
	Text        string `json:"text"`
	Base64      string `json:"base64,omitempty"` // raw bytes when not valid UTF-8
}

type Versions struct {
	Runner string `json:"runner"`
	Ninfer string `json:"ninfer"`
	// Engine is the engine of the run ("ninfer", "basalt"; Stage 21.8); Ninfer is empty for
	// a Basalt run.
	Engine string `json:"engine,omitempty"`
}

// Analysis says where and why the tool JSON inside the markup breaks.
type Analysis struct {
	Markup           string     `json:"markup"`
	ToolName         *string    `json:"toolName"`
	EndMarker        bool       `json:"endMarker"`
	ReplacementChars int        `json:"replacementChars"` // U+FFFD in the JSON
	ControlChars     int        `json:"controlChars"`     // C0 controls other than \t \n \r
	JSONError        *JSONError `json:"jsonError"`
}

type JSONError struct {
	Message string `json:"message"`
	Offset  int    `json:"offset"` // byte offset of the offending byte in the JSON text
	Before  string `json:"before"` // up to 60 characters before it
	After   string `json:"after"`  // up to 30 characters from it on
	Hex     string `json:"hex"`    // 12 bytes either side
}

// Warning is a server "tool markup returned as text" line seen at At.
type Warning struct {
	At     time.Time
	Line   string
	Reason string
}

// Choice is choice 0 of a chat response.
type Choice struct {
	Content      string
	FinishReason *string
	ToolCalls    int
}

// ExtractChoice reads choice 0 from a JSON body or an SSE stream. A body that is not JSON
// (e.g. truncated) is returned as content so the markup can still be found.
func ExtractChoice(body []byte, contentType string) Choice {
	var out Choice
	if strings.Contains(strings.ToLower(contentType), "event-stream") {
		var content strings.Builder
		for _, line := range strings.Split(string(body), "\n") {
			line = strings.TrimRight(line, "\r")
			if !strings.HasPrefix(line, "data:") {
				continue
			}
			data := strings.TrimSpace(line[5:])
			if data == "" || data == "[DONE]" {
				continue
			}
			var chunk struct {
				Choices []struct {
					Index        int     `json:"index"`
					FinishReason *string `json:"finish_reason"`
					Delta        struct {
						Content   *string `json:"content"`
						ToolCalls []struct {
							Function struct {
								Name string `json:"name"`
							} `json:"function"`
						} `json:"tool_calls"`
					} `json:"delta"`
				} `json:"choices"`
			}
			if json.Unmarshal([]byte(data), &chunk) != nil {
				continue
			}
			for _, ch := range chunk.Choices {
				if ch.Index != 0 {
					continue
				}
				if ch.FinishReason != nil && *ch.FinishReason != "" {
					out.FinishReason = ch.FinishReason
				}
				if ch.Delta.Content != nil {
					content.WriteString(*ch.Delta.Content)
				}
				for _, tc := range ch.Delta.ToolCalls {
					if tc.Function.Name != "" {
						out.ToolCalls++
					}
				}
			}
		}
		out.Content = content.String()
		return out
	}
	var resp struct {
		Choices []struct {
			FinishReason *string `json:"finish_reason"`
			Message      struct {
				Content   json.RawMessage   `json:"content"`
				ToolCalls []json.RawMessage `json:"tool_calls"`
			} `json:"message"`
		} `json:"choices"`
	}
	if json.Unmarshal(body, &resp) != nil {
		out.Content = string(body)
		return out
	}
	if len(resp.Choices) > 0 {
		ch := resp.Choices[0]
		json.Unmarshal(ch.Message.Content, &out.Content)
		if ch.FinishReason != nil && *ch.FinishReason != "" {
			out.FinishReason = ch.FinishReason
		}
		out.ToolCalls = len(ch.Message.ToolCalls)
	}
	return out
}

var nameRE = regexp.MustCompile(`^\s*\{\s*"name"\s*:\s*"([^"\\]*)"`)

// BasaltEndMarker closes Basalt's tool markup.
const BasaltEndMarker = "</tool_call>"

var basaltNameRE = regexp.MustCompile(`^\s*<function=([^>\s]+)>`)

// AnalyzeMarkup finds ninfer's or Basalt's markup in content and checks its JSON; nil when
// there is none. Basalt's markup (Stage 21.8) is not JSON: name, end marker and odd characters.
func AnalyzeMarkup(content string) *Analysis { return AnalyzeMarkupFor("", content) }

// AnalyzeMarkupFor is AnalyzeMarkup for an engine's answer (proxy.Markers): llama.cpp's is
// `<tool_call>` or Muse Glimmer's `<|message|>`, which in another engine's text is not markup.
func AnalyzeMarkupFor(engine, content string) *Analysis {
	if engine == "llamacpp" {
		if a := analyzeBasalt(content); a != nil {
			return a
		}
		return analyzeMessage(content)
	}
	i := strings.Index(content, proxy.Marker)
	if i < 0 {
		return analyzeBasalt(content)
	}
	rest := content[i+len(proxy.Marker):]
	j := strings.Index(rest, EndMarker)
	js, markup := rest, content[i:]
	if j >= 0 {
		js = rest[:j]
		markup = content[i : i+len(proxy.Marker)+j+len(EndMarker)]
	}
	a := &Analysis{Markup: markup, EndMarker: j >= 0}
	if m := nameRE.FindStringSubmatch(js); m != nil {
		a.ToolName = &m[1]
	}
	countOdd(a, js)
	var v any
	if err := json.Unmarshal([]byte(js), &v); err != nil {
		off := len(js)
		var se *json.SyntaxError
		if errors.As(err, &se) && se.Offset > 0 && int(se.Offset) <= len(js) {
			off = int(se.Offset) - 1 // Offset counts the bytes read, the bad one included
			if strings.Contains(se.Error(), "unexpected end") {
				off = len(js)
			}
		}
		a.JSONError = &JSONError{
			Message: err.Error(), Offset: off,
			Before: lastRunes(js[:off], 60), After: firstRunes(js[off:], 30),
			Hex: hexSpaced([]byte(js[max(0, off-12):min(len(js), off+12)])),
		}
	}
	return a
}

func analyzeBasalt(content string) *Analysis {
	i := strings.Index(content, proxy.BasaltMarker)
	if i < 0 {
		return nil
	}
	rest := content[i+len(proxy.BasaltMarker):]
	j := strings.Index(rest, BasaltEndMarker)
	body, markup := rest, content[i:]
	if j >= 0 {
		body = rest[:j]
		markup = content[i : i+len(proxy.BasaltMarker)+j+len(BasaltEndMarker)]
	}
	a := &Analysis{Markup: markup, EndMarker: j >= 0}
	if m := basaltNameRE.FindStringSubmatch(body); m != nil {
		a.ToolName = &m[1]
	}
	countOdd(a, body)
	return a
}

// messageNameRE is a recipient in Muse Glimmer's channel markup; self, commentary, analysis and
// final are channels, not tools.
var messageNameRE = regexp.MustCompile(`to=([^\s<]+)<\|message\|>`)

// analyzeMessage: Muse Glimmer's markup on llama.cpp (Stage 36.1): from the first `<|message|>`
// on, the tool name from the last `to=NAME<|message|>` that is not a channel. No end marker.
func analyzeMessage(content string) *Analysis {
	i := strings.Index(content, proxy.MessageMarker)
	if i < 0 {
		return nil
	}
	a := &Analysis{Markup: content[i:]}
	for _, m := range messageNameRE.FindAllStringSubmatch(content, -1) {
		switch m[1] {
		case "self", "commentary", "analysis", "final":
		default:
			name := m[1]
			a.ToolName = &name
		}
	}
	countOdd(a, content[i:])
	return a
}

// countOdd counts U+FFFD and C0 controls other than \t \n \r.
func countOdd(a *Analysis, s string) {
	for _, r := range s {
		switch {
		case r == utf8.RuneError:
			a.ReplacementChars++
		case r < 0x20 && r != '\t' && r != '\n' && r != '\r':
			a.ControlChars++
		}
	}
}

func lastRunes(s string, n int) string {
	i := len(s)
	for ; n > 0 && i > 0; n-- {
		_, size := utf8.DecodeLastRuneInString(s[:i])
		i -= size
	}
	return s[i:]
}

func firstRunes(s string, n int) string {
	i := 0
	for ; n > 0 && i < len(s); n-- {
		_, size := utf8.DecodeRuneInString(s[i:])
		i += size
	}
	return s[:i]
}

func hexSpaced(b []byte) string {
	parts := make([]string, len(b))
	for i := range b {
		parts[i] = hex.EncodeToString(b[i : i+1])
	}
	return strings.Join(parts, " ")
}

// PickWarnings returns the warnings logged while the request ran (start .. end + WarnSlack).
func PickWarnings(ws []Warning, start, end time.Time) []Warning {
	var out []Warning
	for _, w := range ws {
		if !w.At.Before(start) && !w.At.After(end.Add(WarnSlack)) {
			out = append(out, w)
		}
	}
	return out
}

// ToolsNotStrict names the function tools in the request without `strict: true`.
func ToolsNotStrict(request json.RawMessage) []string {
	var body struct {
		Tools []struct {
			Type     string `json:"type"`
			Function *struct {
				Name   string          `json:"name"`
				Strict json.RawMessage `json:"strict"`
			} `json:"function"`
		} `json:"tools"`
	}
	out := []string{}
	if json.Unmarshal(request, &body) != nil {
		return out
	}
	for _, t := range body.Tools {
		if t.Type == "function" && t.Function != nil && string(t.Function.Strict) != "true" {
			out = append(out, t.Function.Name)
		}
	}
	return out
}

// Context is what the app knows besides the capture.
type Context struct {
	ProxyID   uint64
	Warnings  []Warning
	ProfileID string
	Ini       string
	Args      []string
	Versions  Versions
}

// Build turns a proxy capture into a record.
func Build(c *proxy.Capture, x Context) *Record {
	end := c.EndedAt
	if end.IsZero() {
		end = time.Now()
	}
	r := &Record{ID: MakeID(end, x.ProxyID), At: end, StartedAt: c.StartedAt, URL: c.URL,
		ServerWarnings: []string{}, ProfileID: x.ProfileID, Ini: x.Ini, Args: x.Args, Versions: x.Versions}
	if r.Args == nil {
		r.Args = []string{}
	}
	var top map[string]json.RawMessage
	if json.Unmarshal(c.SentBody, &top) == nil && top != nil {
		r.Request = json.RawMessage(c.SentBody)
		json.Unmarshal(top["stream"], &r.Stream)
	} else if c.SentBody != nil {
		s := strings.ToValidUTF8(string(c.SentBody), "�")
		r.RequestText = &s
	}
	r.Strict = StrictInfo{Marked: c.StrictMarked, Retried: c.StrictRetry, Error: c.StrictError,
		ToolsNotStrict: ToolsNotStrict(r.Request)}
	valid := utf8.Valid(c.Response)
	r.Response = Response{Status: c.Status, ContentType: c.ContentType, Bytes: c.ResponseBytes,
		Truncated: c.ResponseTruncated, ValidUTF8: valid, Text: strings.ToValidUTF8(string(c.Response), "�")}
	if r.Response.Bytes == 0 {
		r.Response.Bytes = int64(len(c.Response))
	}
	if !valid {
		r.Response.Base64 = base64.StdEncoding.EncodeToString(c.Response)
	}
	ch := ExtractChoice(c.Response, c.ContentType)
	r.FinishReason, r.ToolCallsParsed = ch.FinishReason, ch.ToolCalls
	r.Analysis = AnalyzeMarkupFor(x.Versions.Engine, ch.Content)
	if r.Analysis != nil {
		r.ToolName = r.Analysis.ToolName
	}
	for _, w := range x.Warnings {
		r.ServerWarnings = append(r.ServerWarnings, w.Line)
		if r.Reason == "" && w.Reason != "" {
			r.Reason = w.Reason
		}
	}
	switch {
	case r.Reason != "":
	case r.FinishReason != nil && *r.FinishReason == "length":
		r.Reason = "output limit"
	case r.Analysis != nil && r.Analysis.JSONError != nil:
		r.Reason = r.Analysis.JSONError.Message
	default:
		r.Reason = "tool markup returned as text"
	}
	return r
}

// Summary is one row of the list.
type Summary struct {
	ID           string    `json:"id"`
	At           time.Time `json:"at"`
	ToolName     *string   `json:"toolName"`
	Reason       string    `json:"reason"`
	ProfileID    string    `json:"profileId"`
	Stream       bool      `json:"stream"`
	StrictMarked int       `json:"strictMarked"`
}

// Summarize returns the list row of a record.
func (r *Record) Summarize() Summary {
	return Summary{ID: r.ID, At: r.At, ToolName: r.ToolName, Reason: r.Reason, ProfileID: r.ProfileID,
		Stream: r.Stream, StrictMarked: r.Strict.Marked}
}

// ErrNotFound is returned for an unknown or invalid id.
var ErrNotFound = errors.New("no such failure record")

// Store reads and writes records in one directory.
type Store struct {
	Dir  string
	mu   sync.Mutex
	keep int
}

// NewStore creates a store; keep < 0 keeps everything.
func NewStore(dir string, keep int) *Store { return &Store{Dir: dir, keep: keep} }

// SetKeep changes the retention (applied on the next Save).
func (s *Store) SetKeep(n int) {
	s.mu.Lock()
	s.keep = n
	s.mu.Unlock()
}

// Path is the file of a record id; "" when the id is not valid.
func (s *Store) Path(id string) string {
	if !ValidID(id) {
		return ""
	}
	return filepath.Join(s.Dir, id+".json")
}

// IDs returns the stored ids, newest first.
func (s *Store) IDs() ([]string, error) {
	ents, err := os.ReadDir(s.Dir)
	if errors.Is(err, os.ErrNotExist) {
		return []string{}, nil
	} else if err != nil {
		return nil, err
	}
	ids := []string{}
	for _, e := range ents {
		id, ok := strings.CutSuffix(e.Name(), ".json")
		if ok && e.Type().IsRegular() && ValidID(id) {
			ids = append(ids, id)
		}
	}
	sort.Sort(sort.Reverse(sort.StringSlice(ids)))
	return ids, nil
}

// Save writes the record atomically and prunes old ones.
func (s *Store) Save(r *Record) error {
	f := s.Path(r.ID)
	if f == "" {
		return fmt.Errorf("invalid failure id %q", r.ID)
	}
	var b bytes.Buffer
	enc := json.NewEncoder(&b)
	enc.SetEscapeHTML(false)
	enc.SetIndent("", "  ")
	if err := enc.Encode(r); err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := os.MkdirAll(s.Dir, 0o755); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(s.Dir, r.ID+".*.tmp")
	if err != nil {
		return err
	}
	_, werr := tmp.Write(b.Bytes())
	cerr := tmp.Close()
	if werr == nil {
		werr = cerr
	}
	if werr == nil {
		werr = os.Rename(tmp.Name(), f)
	}
	if werr != nil {
		os.Remove(tmp.Name())
		return werr
	}
	return s.pruneLocked()
}

func (s *Store) pruneLocked() error {
	if s.keep < 0 {
		return nil
	}
	ids, err := s.IDs()
	if err != nil {
		return err
	}
	for i := s.keep; i < len(ids); i++ {
		if err := os.Remove(s.Path(ids[i])); err != nil && !errors.Is(err, os.ErrNotExist) {
			return err
		}
	}
	return nil
}

// Raw returns the stored file.
func (s *Store) Raw(id string) ([]byte, error) {
	f := s.Path(id)
	if f == "" {
		return nil, ErrNotFound
	}
	b, err := os.ReadFile(f)
	if errors.Is(err, os.ErrNotExist) {
		return nil, ErrNotFound
	}
	return b, err
}

// Get loads one record.
func (s *Store) Get(id string) (*Record, error) {
	b, err := s.Raw(id)
	if err != nil {
		return nil, err
	}
	var r Record
	if err := json.Unmarshal(b, &r); err != nil {
		return nil, fmt.Errorf("failure record %s: %w", id, err)
	}
	return &r, nil
}

// List returns summaries, newest first; unreadable files are skipped.
func (s *Store) List() ([]Summary, error) {
	ids, err := s.IDs()
	if err != nil {
		return nil, err
	}
	out := []Summary{}
	for _, id := range ids {
		if r, err := s.Get(id); err == nil {
			out = append(out, r.Summarize())
		}
	}
	return out, nil
}

// Delete removes one record.
func (s *Store) Delete(id string) error {
	f := s.Path(id)
	if f == "" {
		return ErrNotFound
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	err := os.Remove(f)
	if errors.Is(err, os.ErrNotExist) {
		return ErrNotFound
	}
	return err
}
