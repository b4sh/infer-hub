package proxy

import (
	"bytes"
	"encoding/json"
	"strings"
	"unicode/utf8"
)

// Marker starts raw tool-call markup that ninfer returned as text (the tool JSON failed to parse).
// It is the default; another engine sets its own (Proxy.SetMarker, engine.ToolMarker).
const Marker = "<|content_invoke_tool_json|>"

// BasaltMarker starts a tool call Basalt could not parse, returned as content
// (`<tool_call><function=NAME>…</tool_call>`, Basalt serve/frontend.py; §3.4, Stage 21.8).
const BasaltMarker = "<tool_call>"

// MessageMarker is in the raw channel markup of Muse Glimmer on llama.cpp when its tool call
// was not parsed (`<|start|>assistant to=NAME<|message|>{…}`, §3.8, Stage 36.1).
const MessageMarker = "<|message|>"

// Markers are the markers replay and failure analysis look for in an answer of an engine
// ("ninfer", "basalt", "llamacpp"; "" for records without one: ninfer's and Basalt's).
// `<|message|>` only for llama.cpp: in another engine's text it is not markup.
func Markers(engine string) []string {
	if engine == "llamacpp" { // Hermes / Qwen `<tool_call>`, Muse Glimmer `<|message|>` (§3.8)
		return []string{BasaltMarker, MessageMarker}
	}
	return []string{Marker, BasaltMarker}
}

const (
	maxContent   = 256 << 10 // accumulated delta.content per SSE choice
	maxJSON      = 32 << 20  // JSON body parsed as a whole; above that, raw search
	snippetRunes = 300
)

// Scanner looks for the marker in a chat-completions response fed chunk by chunk.
type Scanner interface {
	Write(p []byte)
	// End returns the text from the marker on (up to 300 characters) when found.
	End() (found bool, snippet string)
}

// NewScanner picks the scanner for a response Content-Type: SSE chunks, a JSON body, or raw bytes.
func NewScanner(contentType string) Scanner { return NewScannerFor(contentType, Marker) }

// NewScannerFor is NewScanner looking for marker (Marker when empty).
func NewScannerFor(contentType, marker string) Scanner {
	if marker == "" {
		marker = Marker
	}
	ct := strings.ToLower(contentType)
	switch {
	case strings.Contains(ct, "text/event-stream"):
		return &sseScanner{marker: marker, content: map[int]*strings.Builder{}, found: -1}
	case strings.Contains(ct, "json"):
		return &jsonScanner{marker: marker}
	default:
		return &rawScanner{marker: marker}
	}
}

func snippetFrom(text, marker string) string {
	i := strings.Index(text, marker)
	if i < 0 {
		return ""
	}
	return truncRunes(text[i:], snippetRunes)
}

func truncRunes(s string, n int) string {
	for i := range s {
		if n == 0 {
			return s[:i]
		}
		n--
	}
	return s
}

// rawScanner searches the byte stream; the marker is ASCII, so no decoding is needed.
type rawScanner struct {
	marker  string
	tail    []byte
	snippet []byte // from the marker on, once found
	found   bool
}

func (s *rawScanner) Write(p []byte) {
	if s.found {
		if len(s.snippet) < snippetRunes*4 {
			s.snippet = append(s.snippet, p[:min(len(p), snippetRunes*4-len(s.snippet))]...)
		}
		return
	}
	buf := append(s.tail, p...)
	if i := bytes.Index(buf, []byte(s.marker)); i >= 0 {
		s.found = true
		rest := buf[i:]
		s.snippet = append([]byte(nil), rest[:min(len(rest), snippetRunes*4)]...)
		return
	}
	keep := min(len(buf), len(s.marker)-1)
	s.tail = append(s.tail[:0:0], buf[len(buf)-keep:]...)
}

func (s *rawScanner) End() (bool, string) {
	if !s.found {
		return false, ""
	}
	b := s.snippet
	for len(b) > 0 && !utf8.Valid(b) { // drop a rune cut at the end
		b = b[:len(b)-1]
	}
	return true, truncRunes(strings.ToValidUTF8(string(b), "�"), snippetRunes)
}

// sseScanner accumulates choices[].delta.content per choice index across `data:` lines.
type sseScanner struct {
	marker  string
	pending []byte
	content map[int]*strings.Builder
	found   int // choice index, -1 = not found
}

func (s *sseScanner) Write(p []byte) {
	s.pending = append(s.pending, p...)
	for {
		i := bytes.IndexByte(s.pending, '\n')
		if i < 0 {
			return
		}
		s.line(s.pending[:i])
		s.pending = s.pending[i+1:]
	}
}

func (s *sseScanner) line(l []byte) {
	l = bytes.TrimRight(l, "\r")
	if !bytes.HasPrefix(l, []byte("data:")) {
		return
	}
	data := bytes.TrimSpace(l[5:])
	if len(data) == 0 || string(data) == "[DONE]" {
		return
	}
	var chunk struct {
		Choices []struct {
			Index int `json:"index"`
			Delta struct {
				Content json.RawMessage `json:"content"`
			} `json:"delta"`
		} `json:"choices"`
	}
	if json.Unmarshal(data, &chunk) != nil {
		return
	}
	for _, ch := range chunk.Choices {
		var c string
		if json.Unmarshal(ch.Delta.Content, &c) != nil || c == "" {
			continue
		}
		b := s.content[ch.Index]
		if b == nil {
			b = &strings.Builder{}
			s.content[ch.Index] = b
		}
		if b.Len() >= maxContent {
			continue
		}
		b.WriteString(c)
		if s.found < 0 && strings.Contains(b.String(), s.marker) {
			s.found = ch.Index
		}
	}
}

func (s *sseScanner) End() (bool, string) {
	if len(s.pending) > 0 {
		s.line(s.pending)
		s.pending = nil
	}
	if s.found < 0 {
		return false, ""
	}
	return true, snippetFrom(s.content[s.found].String(), s.marker)
}

// jsonScanner parses the whole body at the end: choices[].message.content.
type jsonScanner struct {
	marker   string
	buf      []byte
	overflow *rawScanner
}

func (s *jsonScanner) Write(p []byte) {
	if s.overflow != nil {
		s.overflow.Write(p)
		return
	}
	s.buf = append(s.buf, p...)
	if len(s.buf) > maxJSON {
		s.overflow = &rawScanner{marker: s.marker}
		s.overflow.Write(s.buf)
		s.buf = nil
	}
}

func (s *jsonScanner) End() (bool, string) {
	if s.overflow != nil {
		return s.overflow.End()
	}
	var body struct {
		Choices []struct {
			Message struct {
				Content json.RawMessage `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if json.Unmarshal(s.buf, &body) != nil {
		r := &rawScanner{marker: s.marker}
		r.Write(s.buf)
		return r.End()
	}
	for _, ch := range body.Choices {
		var c string
		if json.Unmarshal(ch.Message.Content, &c) == nil && strings.Contains(c, s.marker) {
			return true, snippetFrom(c, s.marker)
		}
	}
	return false, ""
}
