package config

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// Stage 21.3: basaltExe / basaltPython.
func TestBasaltSettingsDefaults(t *testing.T) {
	d := DefaultSettings()
	if d.BasaltExe != "" || d.BasaltPython != "" || d.BasaltPythonPath() != "" {
		t.Fatalf("%+v", d)
	}
	if err := d.Validate(); err != nil {
		t.Fatal(err)
	}
	// a settings.json without the fields loads with them empty
	s, _ := Open(t.TempDir())
	os.WriteFile(s.settingsPath(), []byte(`{"ninferServe":"C:\\x\\ninfer-serve.exe"}`), 0o644)
	st, err := s.Settings()
	if err != nil || st.BasaltExe != "" || st.BasaltPython != "" || st.NinferServe != `C:\x\ninfer-serve.exe` {
		t.Fatalf("%+v %v", st, err)
	}
	st.BasaltExe, st.BasaltPython = `C:\b\bin\basalt.exe`, `C:\py\python.exe`
	if err := s.SaveSettings(st); err != nil {
		t.Fatal(err)
	}
	b, _ := os.ReadFile(s.settingsPath())
	if !strings.Contains(string(b), `"basaltExe"`) || !strings.Contains(string(b), `"basaltPython"`) {
		t.Fatalf("%s", b)
	}
	back, _ := s.Settings()
	if back != st {
		t.Fatalf("round trip %+v", back)
	}
}

func TestBasaltSettingsValidate(t *testing.T) {
	for _, c := range []struct {
		exe, py, want string
	}{
		{`C:\b\bin\basalt.exe`, "", ""},
		{`C:\b\bin\BASALT.EXE`, `C:\py\python.exe`, ""},
		{`bin\basalt.exe`, "", "basaltExe must be an absolute path"},
		{`C:\b\bin\strata.exe`, "", "basaltExe must name basalt.exe"},
		{`C:\b\bin\basalt.exe`, `python.exe`, "basaltPython must be an absolute path"},
	} {
		s := DefaultSettings()
		s.BasaltExe, s.BasaltPython = c.exe, c.py
		err := s.Validate()
		if c.want == "" && err != nil || c.want != "" && (err == nil || !strings.Contains(err.Error(), c.want)) {
			t.Errorf("%q %q: %v, want %q", c.exe, c.py, err, c.want)
		}
	}
}

func TestBasaltPythonPath(t *testing.T) {
	top := t.TempDir()
	exe := filepath.Join(top, "bin", "basalt.exe")
	if BasaltTop(exe) != top {
		t.Fatal(BasaltTop(exe))
	}
	def := BasaltDefaultPython(exe)
	if def != filepath.Join(top, ".venv", "Scripts", "python.exe") {
		t.Fatal(def)
	}
	s := Settings{BasaltExe: exe}
	if s.BasaltPythonPath() != "" {
		t.Fatal("default used although it does not exist")
	}
	os.MkdirAll(filepath.Dir(def), 0o755)
	os.WriteFile(def, []byte("x"), 0o644)
	if s.BasaltPythonPath() != def {
		t.Fatal("existing default not used")
	}
	s.BasaltPython = `C:\other\python.exe`
	if s.BasaltPythonPath() != `C:\other\python.exe` {
		t.Fatal("set python not used")
	}
}
