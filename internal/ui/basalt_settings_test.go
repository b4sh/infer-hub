package ui

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"infer-hub/internal/app"
)

// Stage 21.3: GET / PUT /api/settings carry basaltExe and basaltPython.
func TestBasaltSettingsAPI(t *testing.T) {
	e := newEnv(t, false)
	top := t.TempDir()
	exe := filepath.Join(top, "bin", "basalt.exe")
	py := filepath.Join(top, ".venv", "Scripts", "python.exe")
	for _, f := range []string{exe, py} {
		os.MkdirAll(filepath.Dir(f), 0o755)
		os.WriteFile(f, []byte("x"), 0o644)
	}
	want(t, e.do(t, "PUT", "/api/settings", `{"basaltExe":"C:\no\basalt.exe"}`), 400)
	body, _ := json.Marshal(map[string]any{"basaltExe": exe})
	r := e.do(t, "PUT", "/api/settings", string(body))
	want(t, r, 200)
	var gs app.SettingsResult
	e.do(t, "GET", "/api/settings", "").json(t, &gs)
	if gs.Settings.BasaltExe != exe || gs.Settings.BasaltPython != "" || !gs.Setup.Basalt.OK || gs.Setup.Basalt.Python != py {
		t.Fatalf("%+v", gs)
	}
	var raw struct{ Settings, Setup map[string]any }
	e.do(t, "GET", "/api/settings", "").json(t, &raw)
	if _, ok := raw.Settings["basaltPython"]; !ok {
		t.Fatalf("basaltPython missing: %v", raw.Settings)
	}
	if _, ok := raw.Setup["basalt"]; !ok {
		t.Fatalf("setup.basalt missing: %v", raw.Setup)
	}
}
