package autostart

import "testing"

func TestCommand(t *testing.T) {
	for _, c := range []struct{ exe, dir, want string }{
		{`C:\Apps\infer-hub.exe`, "", `"C:\Apps\infer-hub.exe"`},
		{`C:\My Apps\infer-hub.exe`, `D:\cfg dir`, `"C:\My Apps\infer-hub.exe" --config-dir "D:\cfg dir"`},
		{`C:\a.exe`, `D:\`, `"C:\a.exe" --config-dir "D:\\"`},
	} {
		if got := Command(c.exe, c.dir); got != c.want {
			t.Errorf("Command(%q, %q) = %s, want %s", c.exe, c.dir, got, c.want)
		}
		if got := Exe(Command(c.exe, c.dir)); got != c.exe {
			t.Errorf("Exe round trip: %q", got)
		}
	}
	for cmd, want := range map[string]string{
		`C:\x.exe --flag`:  `C:\x.exe`,
		`  "C:\a b\x.exe"`: `C:\a b\x.exe`,
		`"C:\open`:         `C:\open`,
		``:                 ``,
	} {
		if got := Exe(cmd); got != want {
			t.Errorf("Exe(%q) = %q, want %q", cmd, got, want)
		}
	}
	if !SameExe(`"c:\APPS\infer-hub.exe" --config-dir x`, `C:\Apps\infer-hub.exe`) || SameExe(`"C:\other.exe"`, `C:\Apps\infer-hub.exe`) {
		t.Fatal("SameExe")
	}
}
