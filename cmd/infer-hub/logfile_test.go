package main

import (
	"bytes"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
	"time"

	"infer-hub/internal/app"
	"infer-hub/internal/proxy"
)

func TestOpenLogAppendsAndTrims(t *testing.T) {
	p := filepath.Join(t.TempDir(), "infer-hub.log")
	f, err := openLog(p, 100)
	if err != nil {
		t.Fatal(err)
	}
	f.WriteString("first\n")
	f.Close()
	f, _ = openLog(p, 100)
	f.WriteString("second\n")
	f.Close()
	if b, _ := os.ReadFile(p); string(b) != "first\nsecond\n" {
		t.Fatalf("got %q", b)
	}

	var big strings.Builder
	for i := 0; i < 50; i++ {
		big.WriteString("line-0123456789\n") // 16 bytes
	}
	os.WriteFile(p, []byte(big.String()), 0o644)
	f, err = openLog(p, 40)
	if err != nil {
		t.Fatal(err)
	}
	f.Close()
	b, _ := os.ReadFile(p)
	if len(b) > 40 || len(b) == 0 || !bytes.HasSuffix(b, []byte("line-0123456789\n")) || !bytes.HasPrefix(b, []byte("line-")) {
		t.Fatalf("trimmed to %q", b)
	}
}

func TestConsoleDateStamp(t *testing.T) {
	var plain, dated bytes.Buffer
	(&console{w: &plain}).printf("hello %d", 1)
	(&console{w: &dated, date: true}).printf("hello %d", 1)
	if !regexp.MustCompile(`^\d\d:\d\d:\d\d hello 1\n$`).MatchString(plain.String()) {
		t.Fatalf("plain %q", plain.String())
	}
	if !regexp.MustCompile(`^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d hello 1\n$`).MatchString(dated.String()) {
		t.Fatalf("dated %q", dated.String())
	}
}

// Stage 24.4: decode-live events are not written to the console / log file.
func TestConsoleIgnoresDecodeLive(t *testing.T) {
	var buf bytes.Buffer
	c := &console{w: &buf, date: true}
	c.onEvent(app.Event{Source: app.SrcProxy, Type: proxy.EventDecodeLive, At: time.Now(),
		Data: proxy.Event{Type: proxy.EventDecodeLive, ID: 1, Chunks: 10, TokS: 25}})
	c.onEvent(app.Event{Source: app.SrcProxy, Type: proxy.EventDecodeLive, At: time.Now(),
		Data: proxy.Event{Type: proxy.EventDecodeLive, ID: 1, Chunks: 12, TokS: 24, Done: true}})
	if buf.Len() != 0 {
		t.Fatalf("console wrote %q", buf.String())
	}
}
