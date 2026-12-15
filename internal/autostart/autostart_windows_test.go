package autostart

import "testing"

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
