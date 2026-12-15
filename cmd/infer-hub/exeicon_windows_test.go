package main

import (
	"os"
	"syscall"
	"testing"
	"unsafe"
)

// TestExeIcon checks that rsrc_windows_amd64.syso gives the exe its icon (the test binary links it too).
func TestExeIcon(t *testing.T) {
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	p, _ := syscall.UTF16PtrFromString(exe)
	n, _, _ := syscall.NewLazyDLL("shell32.dll").NewProc("ExtractIconExW").Call(
		uintptr(unsafe.Pointer(p)), ^uintptr(0), 0, 0, 0) // index -1: count the icons
	if n != 1 {
		t.Fatalf("exe has %d icon groups, want 1", n)
	}
}
