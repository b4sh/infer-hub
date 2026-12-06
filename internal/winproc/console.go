package winproc

import (
	"os"
	"syscall"
)

const attachParentProcess = ^uintptr(0) // ATTACH_PARENT_PROCESS (DWORD -1)

// usable reports whether h is an open handle (console, file or pipe).
func usable(h syscall.Handle) bool {
	if h == 0 || h == syscall.InvalidHandle {
		return false
	}
	t, err := syscall.GetFileType(h)
	return err == nil && t != 0 // FILE_TYPE_UNKNOWN
}

// SetupConsole gives a GUI-subsystem process working stdout / stderr for console mode: handles
// that are already usable (redirected to a file or pipe, or a console) are kept; otherwise it
// attaches to the parent's console or, when there is none, opens a new one. It reports whether
// a new console window was allocated.
func SetupConsole() (allocated bool) {
	if usable(syscall.Stdout) && usable(syscall.Stderr) {
		return false
	}
	if r, _, _ := procAttachCons.Call(attachParentProcess); r == 0 {
		procAllocConsole.Call()
		allocated = true
	}
	if out, err := os.OpenFile("CONOUT$", os.O_RDWR, 0); err == nil {
		if !usable(syscall.Stdout) {
			os.Stdout = out
		}
		if !usable(syscall.Stderr) {
			os.Stderr = out
		}
	}
	if !usable(syscall.Stdin) {
		if in, err := os.OpenFile("CONIN$", os.O_RDWR, 0); err == nil {
			os.Stdin = in
		}
	}
	return allocated
}
