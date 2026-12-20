package config

import (
	"os"
	"strings"
	"testing"
)

// Stage 36.3: llamaServerExe.
func TestLlamaSettings(t *testing.T) {
	d := DefaultSettings()
	if d.LlamaServerExe != "" {
		t.Fatal(d.LlamaServerExe)
	}
	s, _ := Open(t.TempDir())
	os.WriteFile(s.settingsPath(), []byte(`{"ninferServe":"C:\\x\\ninfer-serve.exe"}`), 0o644)
	st, err := s.Settings()
	if err != nil || st.LlamaServerExe != "" {
		t.Fatalf("%+v %v", st, err)
	}
	st.LlamaServerExe = `C:\llama\llama-server.exe`
	if err := s.SaveSettings(st); err != nil {
		t.Fatal(err)
	}
	if b, _ := os.ReadFile(s.settingsPath()); !strings.Contains(string(b), `"llamaServerExe"`) {
		t.Fatalf("%s", b)
	}
	if back, _ := s.Settings(); back != st {
		t.Fatalf("round trip %+v", back)
	}
	for _, c := range []struct{ exe, want string }{
		{`C:\l\llama-server.exe`, ""},
		{`C:\l\LLAMA-SERVER.EXE`, ""},
		{`l\llama-server.exe`, "llamaServerExe must be an absolute path"},
		{`C:\l\llama-cli.exe`, "llamaServerExe must name llama-server.exe"},
	} {
		v := DefaultSettings()
		v.LlamaServerExe = c.exe
		err := v.Validate()
		if c.want == "" && err != nil || c.want != "" && (err == nil || !strings.Contains(err.Error(), c.want)) {
			t.Errorf("%q: %v, want %q", c.exe, err, c.want)
		}
	}
}
