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

// TestRegistryRoundTrip writes, reads and deletes a test value under the real Run key.
func TestRegistryRoundTrip(t *testing.T) {
	r := Registry{Name: "infer-hub-test"}
	defer r.Delete()
	if err := r.Delete(); err != nil {
		t.Fatal("delete of an absent value:", err)
	}
	if _, ok, err := r.Get(); ok || err != nil {
		t.Fatalf("absent value: ok %v err %v", ok, err)
	}
	cmd := Command(`C:\Program Files\infer-hub\infer-hub.exe`, `C:\cfg`)
	if err := r.Set(cmd); err != nil {
		t.Fatal(err)
	}
	if got, ok, err := r.Get(); !ok || err != nil || got != cmd {
		t.Fatalf("got %q ok %v err %v", got, ok, err)
	}
	if err := r.Delete(); err != nil {
		t.Fatal(err)
	}
	if _, ok, _ := r.Get(); ok {
		t.Fatal("value still there")
	}
}
