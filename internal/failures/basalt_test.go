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

// Review of Stage 36: `<|message|>` is markup only in a llama.cpp answer; llama.cpp's
// `<tool_call>` (Hermes / Qwen families) is found too.
func TestMarkersPerEngine(t *testing.T) {
	text := "the channel token <|message|> in plain prose"
	if AnalyzeMarkup(text) != nil || AnalyzeMarkupFor("ninfer", text) != nil || AnalyzeMarkupFor("basalt", text) != nil {
		t.Fatal("message marker counted for ninfer / Basalt")
	}
	if got, _ := Classify(200, jsonResp(text, "stop")); got == ResultMarkup {
		t.Fatal("replay: message marker counted without an engine")
	}
	a := AnalyzeMarkupFor("llamacpp", testsrv.LlamaMarkup)
	if a == nil || a.ToolName == nil || *a.ToolName != "shell" {
		t.Fatalf("%+v", a)
	}
	if b := AnalyzeMarkupFor("llamacpp", "x "+testsrv.BasaltMarkup); b == nil || *b.ToolName != "shell" {
		t.Fatalf("%+v", b)
	}
	if got, _ := ClassifyFor("llamacpp", 200, jsonResp(testsrv.LlamaMarkup, "stop")); got != ResultMarkup {
		t.Fatal(got)
	}
	// ninfer's marker is not llama.cpp's
	if AnalyzeMarkupFor("llamacpp", proxy.Marker+`{"name":"x"}`) != nil {
		t.Fatal("ninfer marker in a llama.cpp answer")
	}
	r := Build(&proxy.Capture{Status: 200, ContentType: "application/json", Response: jsonResp(testsrv.LlamaMarkup, "stop"),
		SentBody: []byte(`{"tools":[]}`)}, Context{Versions: Versions{Runner: "t", Engine: "llamacpp"}})
	if r.ToolName == nil || *r.ToolName != "shell" {
		t.Fatalf("%+v", r)
	}
}
