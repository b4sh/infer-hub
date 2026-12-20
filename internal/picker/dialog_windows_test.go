package picker

import (
	"context"
	"errors"
	"os"
	"syscall"
	"testing"
	"time"
	"unsafe"
)

// TestRealDialog opens each dialog on the desktop for a moment, checks that it is above all
// normal windows and closes it through the context. It needs an interactive desktop:
// INFER_HUB_DIALOG_TEST=1.
func TestRealDialog(t *testing.T) {
	if os.Getenv("INFER_HUB_DIALOG_TEST") != "1" {
		t.Skip("set INFER_HUB_DIALOG_TEST=1")
	}
	for _, k := range []Kind{Models, Ninfer, Basalt, Python, Llama} {
		ctx, cancel := context.WithTimeout(context.Background(), 2500*time.Millisecond)
		above := make(chan string, 1)
		go func() {
			time.Sleep(1500 * time.Millisecond)
			above <- checkOnTop(specs[k].title)
		}()
		start := time.Now()
		_, err := Pick(ctx, Request{Kind: k, Start: t.TempDir()})
		cancel()
		if d := time.Since(start); !errors.Is(err, ErrCancelled) || d < 2400*time.Millisecond || d > 9*time.Second {
			t.Fatalf("%s: %v after %s", k, err, d)
		}
		if s := <-above; s != "" {
			t.Errorf("%s: %s", k, s)
		}
	}
}

// checkOnTop walks up the z-order from the dialog: only topmost windows may be above it (the
// topmost style alone says nothing about its place).
func checkOnTop(title string) string {
	const (
		gwHwndPrev  = 3
		gwlExStyle  = ^uintptr(19) // -20
		wsExTopmost = 0x8
	)
	class, _ := syscall.UTF16PtrFromString("#32770")
	name, _ := syscall.UTF16PtrFromString(title)
	h, _, _ := user32.NewProc("FindWindowW").Call(uintptr(unsafe.Pointer(class)), uintptr(unsafe.Pointer(name)))
	if h == 0 {
		return "dialog not found"
	}
	for {
		style, _, _ := user32.NewProc("GetWindowLongW").Call(h, gwlExStyle)
		if visible, _, _ := isWindowVisible.Call(h); visible != 0 && style&wsExTopmost == 0 {
			return "the dialog is not topmost or a normal window is above it"
		}
		if h, _, _ = getWindow.Call(h, gwHwndPrev); h == 0 {
			return ""
		}
	}
}
