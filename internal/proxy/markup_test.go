package proxy

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func fx(t *testing.T, name string) []byte {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("testdata", name))
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// scan feeds buf in chunks so UTF-8 sequences and SSE lines get split.
func scan(contentType string, buf []byte, chunk int) (bool, string) {
	s := NewScanner(contentType)
	for i := 0; i < len(buf); i += chunk {
		s.Write(buf[i:min(i+chunk, len(buf))])
	}
	return s.End()
}

func sseOf(pieces ...string) []byte {
	var b strings.Builder
	for _, p := range pieces {
		c, _ := json.Marshal(map[string]any{"object": "chat.completion.chunk",
			"choices": []any{map[string]any{"index": 0, "delta": map[string]any{"content": p}, "finish_reason": nil}}})
		b.WriteString("data: " + string(c) + "\n\n")
	}
	b.WriteString("data: [DONE]\n\n")
	return []byte(b.String())
}

func TestRealMalformedJSONDetected(t *testing.T) {
	found, snip := scan("application/json; charset=utf-8", fx(t, "resp-toolmarkup.json"), 7)
	if !found || !strings.HasPrefix(snip, Marker+`{"name":"question"`) {
		t.Fatalf("%v %q", found, snip)
	}
}

func TestRealGoodResponsesNotFlagged(t *testing.T) {
	cases := map[string]string{"resp-toolcall.json": "application/json", "resp-toolcall-stream.sse": "text/event-stream",
		"resp-stream-no-toolcall.sse": "text/event-stream"}
	for f, ct := range cases {
		if found, _ := scan(ct, fx(t, f), 7); found {
			t.Errorf("%s flagged", f)
		}
	}
}

func TestMarkupSplitAcrossDeltasAndChunks(t *testing.T) {
	var body struct {
		Choices []struct {
			Message struct{ Content string } `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(fx(t, "resp-toolmarkup.json"), &body); err != nil {
		t.Fatal(err)
	}
	content := []rune(body.Choices[0].Message.Content)
	var pieces []string
	for i := 0; i < len(content); i += 3 {
		pieces = append(pieces, string(content[i:min(i+3, len(content))]))
	}
	for _, chunk := range []int{1, 5, 64} {
		found, snip := scan("text/event-stream", sseOf(pieces...), chunk)
		if !found || !strings.Contains(snip, "„ulubiony") {
			t.Errorf("chunk %d: %v %q", chunk, found, snip)
		}
	}
}

func TestSSECRLFAndReasoningOnly(t *testing.T) {
	crlf := strings.ReplaceAll(string(sseOf("a", Marker, "b")), "\n", "\r\n")
	if found, _ := scan("text/event-stream", []byte(crlf), 4); !found {
		t.Fatal("CRLF SSE not detected")
	}
	c, _ := json.Marshal(map[string]any{"choices": []any{map[string]any{"index": 0, "delta": map[string]any{"reasoning_content": Marker}}}})
	if found, _ := scan("text/event-stream", []byte("data: "+string(c)+"\n\n"), 4); found {
		t.Fatal("markup in reasoning flagged")
	}
	// last line without a trailing newline
	c, _ = json.Marshal(map[string]any{"choices": []any{map[string]any{"index": 1, "delta": map[string]any{"content": Marker}}}})
	if found, _ := scan("text/event-stream", []byte("data:"+string(c)), 3); !found {
		t.Fatal("unterminated last line not scanned")
	}
}

func TestRawFallbacks(t *testing.T) {
	if found, _ := scan("application/json", []byte(`{"broken": "`+Marker), 3); !found {
		t.Fatal("broken JSON")
	}
	if found, snip := scan("", []byte("xx"+Marker+"yy"), 2); !found || snip != Marker+"yy" {
		t.Fatalf("unknown type: %q", snip)
	}
	if found, _ := scan("text/plain", []byte("nothing here"), 2); found {
		t.Fatal("false positive")
	}
}

func TestSnippetLimits(t *testing.T) {
	long := Marker + strings.Repeat("ż", 1000)
	_, snip := scan("", []byte(long), 5)
	if n := len([]rune(snip)); n != snippetRunes || !strings.HasPrefix(snip, Marker) {
		t.Fatalf("raw snippet runes %d", n)
	}
	b, _ := json.Marshal(map[string]any{"choices": []any{map[string]any{"message": map[string]any{"content": "x" + long}}}})
	_, snip = scan("application/json", b, 100)
	if len([]rune(snip)) != snippetRunes || !strings.HasPrefix(snip, Marker) {
		t.Fatalf("json snippet %q", snip[:40])
	}
}
