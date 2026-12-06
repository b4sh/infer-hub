package failures

import (
	"strings"
	"testing"

	"infer-hub/internal/proxy"
	"infer-hub/internal/testsrv"
)

// Stage 21.8: Basalt's markup is found and analysed (name, end marker, odd characters; no JSON
// check) and replay classifies it as markup.
func TestAnalyzeBasaltMarkup(t *testing.T) {
	a := AnalyzeMarkup("Let me look. " + testsrv.BasaltMarkup + " after")
	if a == nil || a.ToolName == nil || *a.ToolName != "shell" || !a.EndMarker || a.JSONError != nil ||
		a.Markup != testsrv.BasaltMarkup {
		t.Fatalf("%+v", a)
	}
	b := AnalyzeMarkup(proxy.BasaltMarker + "<function=write>\n<parameter=content>a\x01b�")
	if b == nil || b.EndMarker || *b.ToolName != "write" || b.ControlChars != 1 || b.ReplacementChars != 1 {
		t.Fatalf("%+v", b)
	}
	if c := AnalyzeMarkup(proxy.BasaltMarker + "garbage"); c == nil || c.ToolName != nil {
		t.Fatalf("%+v", c)
	}
	if AnalyzeMarkup("plain answer about tool_call tags") != nil {
		t.Fatal("no markup found")
	}
	if got, d := Classify(200, jsonResp(testsrv.BasaltMarkup, "stop")); got != ResultMarkup || !strings.HasPrefix(d, "<tool_call>") {
		t.Fatal(got, d)
	}
	r := Build(&proxy.Capture{Status: 200, ContentType: "application/json", Response: jsonResp(testsrv.BasaltMarkup, "stop"),
		SentBody: []byte(`{"tools":[]}`)}, Context{Versions: Versions{Runner: "t", Engine: "basalt"}})
	if r.ToolName == nil || *r.ToolName != "shell" || r.Reason != "tool markup returned as text" || r.Versions.Engine != "basalt" {
		t.Fatalf("%+v", r)
	}
}
