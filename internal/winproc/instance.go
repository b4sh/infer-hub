package winproc

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"path/filepath"
	"strings"
	"syscall"
	"unsafe"
)

var (
	kernel32         = syscall.NewLazyDLL("kernel32.dll")
	procCreateMutexW = kernel32.NewProc("CreateMutexW")
	procAttachCons   = kernel32.NewProc("AttachConsole")
	procAllocConsole = kernel32.NewProc("AllocConsole")
)

const errorAlreadyExists = syscall.Errno(183)

// MutexName is the single-instance mutex name for a config directory (case-insensitive path).
func MutexName(configDir string) string {
	p, err := filepath.Abs(configDir)
	if err != nil {
		p = configDir
	}
	sum := sha256.Sum256([]byte(strings.ToLower(filepath.Clean(p))))
	return `Local\infer-hub-` + hex.EncodeToString(sum[:8])
}

// Mutex is a held named mutex.
type Mutex struct{ h syscall.Handle }

// Release closes the mutex handle.
func (m *Mutex) Release() {
	if m != nil && m.h != 0 {
		syscall.CloseHandle(m.h)
		m.h = 0
	}
}

// ErrRunning means another process holds the mutex.
var ErrRunning = errors.New("another instance is running")

// AcquireMutex creates the named mutex; ErrRunning when it already exists.
func AcquireMutex(name string) (*Mutex, error) {
	n, err := syscall.UTF16PtrFromString(name)
	if err != nil {
		return nil, err
	}
	h, _, e := procCreateMutexW.Call(0, 0, uintptr(unsafe.Pointer(n)))
	if h == 0 {
		return nil, e
	}
	if e == errorAlreadyExists {
		syscall.CloseHandle(syscall.Handle(h))
		return nil, ErrRunning
	}
	return &Mutex{h: syscall.Handle(h)}, nil
}
