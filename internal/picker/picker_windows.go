package picker

import (
	"context"
	"fmt"
	"runtime"
	"syscall"
	"time"
	"unsafe"
)

var (
	ole32   = syscall.NewLazyDLL("ole32.dll")
	shell32 = syscall.NewLazyDLL("shell32.dll")
	user32  = syscall.NewLazyDLL("user32.dll")
	kernel  = syscall.NewLazyDLL("kernel32.dll")

	coInitializeEx      = ole32.NewProc("CoInitializeEx")
	coUninitialize      = ole32.NewProc("CoUninitialize")
	coCreateInstance    = ole32.NewProc("CoCreateInstance")
	coTaskMemFree       = ole32.NewProc("CoTaskMemFree")
	shCreateItem        = shell32.NewProc("SHCreateItemFromParsingName")
	createWindowEx      = user32.NewProc("CreateWindowExW")
	destroyWindow       = user32.NewProc("DestroyWindow")
	getForegroundWindow = user32.NewProc("GetForegroundWindow")
	getWindowRect       = user32.NewProc("GetWindowRect")
	getSystemMetrics    = user32.NewProc("GetSystemMetrics")
	enumThreadWindows   = user32.NewProc("EnumThreadWindows")
	isWindowVisible     = user32.NewProc("IsWindowVisible")
	getClassName        = user32.NewProc("GetClassNameW")
	getWindow           = user32.NewProc("GetWindow")
	setForegroundWindow = user32.NewProc("SetForegroundWindow")
	postMessage         = user32.NewProc("PostMessageW")
	setThreadDPI        = user32.NewProc("SetThreadDpiAwarenessContext") // Windows 10 1607+
	getCurrentThreadID  = kernel.NewProc("GetCurrentThreadId")
)

var (
	clsidFileOpenDialog = syscall.GUID{Data1: 0xDC1C5A9C, Data2: 0xE88A, Data3: 0x4DDE, Data4: [8]byte{0xA5, 0xA1, 0x60, 0xF8, 0x2A, 0x20, 0xAE, 0xF7}}
	iidFileOpenDialog   = syscall.GUID{Data1: 0xD57C7288, Data2: 0xD4AD, Data3: 0x4768, Data4: [8]byte{0xBE, 0x02, 0x9D, 0x96, 0x95, 0x32, 0xD9, 0x60}}
	iidShellItem        = syscall.GUID{Data1: 0x43826D1E, Data2: 0xE718, Data3: 0x42EE, Data4: [8]byte{0xBC, 0x55, 0xA1, 0xE2, 0x61, 0xC3, 0x7B, 0xFE}}
)

const (
	coinitApartmentThreaded = 0x2
	coinitDisableOLE1DDE    = 0x4
	clsctxInprocServer      = 0x1

	// vtable slots
	slotRelease        = 2
	slotShow           = 3
	slotSetFileTypes   = 4
	slotSetOptions     = 9
	slotSetFolder      = 12
	slotSetTitle       = 17
	slotGetResult      = 20
	slotGetDisplayName = 5 // IShellItem

	fosNoChangeDir     = 0x8
	fosPickFolders     = 0x20
	fosForceFileSystem = 0x40
	fosPathMustExist   = 0x800
	fosFileMustExist   = 0x1000

	sigdnFileSysPath = 0x80058000
	hrCancelled      = 0x800704C7 // HRESULT_FROM_WIN32(ERROR_CANCELLED)

	wsPopup        = 0x80000000
	wsVisible      = 0x10000000
	wsExTopmost    = 0x8
	wsExToolWindow = 0x80

	gwOwner   = 4
	wmCommand = 0x111
	idCancel  = 2
)

// comObject is a COM interface pointer's target.
type comObject struct{ vtbl *[32]uintptr }

// call calls the method in a vtable slot; a failed HRESULT is an error.
//
//go:uintptrescapes
func (o *comObject) call(slot int, args ...uintptr) error {
	r, _, _ := syscall.SyscallN(o.vtbl[slot], append([]uintptr{uintptr(unsafe.Pointer(o))}, args...)...)
	return hresult(r)
}

type hrError uint32

func (e hrError) Error() string { return fmt.Sprintf("file dialog: HRESULT 0x%08X", uint32(e)) }

func hresult(r uintptr) error {
	if int32(r) >= 0 {
		return nil
	}
	if uint32(r) == hrCancelled {
		return ErrCancelled
	}
	return hrError(uint32(r))
}

type filterSpec struct{ name, pattern *uint16 }

func show(ctx context.Context, sp spec, dir string) (string, error) {
	type result struct {
		path string
		err  error
	}
	tid := make(chan uintptr, 1)
	done := make(chan result, 1)
	go func() {
		// never unlocked: the thread (COM apartment, DPI mode) ends with this goroutine
		runtime.LockOSThread()
		id, _, _ := getCurrentThreadID.Call()
		tid <- id
		p, err := dialog(sp, dir)
		done <- result{p, err}
	}()
	id := <-tid
	tick := time.NewTicker(50 * time.Millisecond)
	defer tick.Stop()
	focused := false
	for {
		select {
		case r := <-done:
			if ctx.Err() != nil {
				return "", ErrCancelled
			}
			return r.path, r.err
		case <-tick.C:
			if focused && ctx.Err() == nil {
				continue
			}
			h := dialogWindow(id)
			if h == 0 {
				continue
			}
			if ctx.Err() != nil {
				postMessage.Call(h, wmCommand, idCancel, 0)
				continue
			}
			setForegroundWindow.Call(h) // the keyboard focus, when Windows allows it
			focused = true
		}
	}
}

// dialog runs the modal dialog on the calling (locked) thread.
func dialog(sp spec, dir string) (string, error) {
	if setThreadDPI.Find() == nil {
		const perMonitorV2 = ^uintptr(3) // -4: sharp on scaled displays
		setThreadDPI.Call(perMonitorV2)
	}
	if r, _, _ := coInitializeEx.Call(0, coinitApartmentThreaded|coinitDisableOLE1DDE); int32(r) < 0 {
		return "", hresult(r)
	}
	defer coUninitialize.Call()
	var d *comObject
	r, _, _ := coCreateInstance.Call(uintptr(unsafe.Pointer(&clsidFileOpenDialog)), 0, clsctxInprocServer,
		uintptr(unsafe.Pointer(&iidFileOpenDialog)), uintptr(unsafe.Pointer(&d)))
	if err := hresult(r); err != nil {
		return "", err
	}
	defer d.call(slotRelease)

	opts := uintptr(fosNoChangeDir | fosForceFileSystem | fosPathMustExist)
	if sp.file == "" {
		opts |= fosPickFolders
	} else {
		opts |= fosFileMustExist
		name, err := syscall.UTF16PtrFromString(sp.file)
		if err != nil {
			return "", err
		}
		f := []filterSpec{{name, name}}
		if err := d.call(slotSetFileTypes, uintptr(len(f)), uintptr(unsafe.Pointer(&f[0]))); err != nil {
			return "", err
		}
	}
	if err := d.call(slotSetOptions, opts); err != nil {
		return "", err
	}
	title, err := syscall.UTF16PtrFromString(sp.title)
	if err != nil {
		return "", err
	}
	if err := d.call(slotSetTitle, uintptr(unsafe.Pointer(title))); err != nil {
		return "", err
	}
	if p, err := syscall.UTF16PtrFromString(dir); dir != "" && err == nil {
		var item *comObject
		r, _, _ := shCreateItem.Call(uintptr(unsafe.Pointer(p)), 0, uintptr(unsafe.Pointer(&iidShellItem)), uintptr(unsafe.Pointer(&item)))
		if hresult(r) == nil { // else the system's default folder
			d.call(slotSetFolder, uintptr(unsafe.Pointer(item)))
			item.call(slotRelease)
		}
	}
	owner, err := topmostOwner()
	if err != nil {
		return "", err
	}
	defer destroyWindow.Call(owner)
	if err := d.call(slotShow, owner); err != nil {
		return "", err
	}
	var item *comObject
	if err := d.call(slotGetResult, uintptr(unsafe.Pointer(&item))); err != nil {
		return "", err
	}
	defer item.call(slotRelease)
	var p *uint16
	if err := item.call(slotGetDisplayName, sigdnFileSysPath, uintptr(unsafe.Pointer(&p))); err != nil {
		return "", err
	}
	defer coTaskMemFree.Call(uintptr(unsafe.Pointer(p)))
	n := 0
	for *(*uint16)(unsafe.Add(unsafe.Pointer(p), n*2)) != 0 {
		n++
	}
	return syscall.UTF16ToString(unsafe.Slice(p, n)), nil
}

// topmostOwner makes the dialog's owner: an empty window, topmost from its creation. The app is in the background while the browser is used; a topmost style
// given to the dialog later is not reliable there (SetWindowPos reports success and leaves it
// behind the other windows), but an owned window is always above its owner.
func topmostOwner() (uintptr, error) {
	class, err := syscall.UTF16PtrFromString("Static")
	if err != nil {
		return 0, err
	}
	// the dialog opens at its owner's corner: over the active window (the browser)
	var rc struct{ left, top, right, bottom int32 }
	fg, _, _ := getForegroundWindow.Call()
	if ok, _, _ := getWindowRect.Call(fg, uintptr(unsafe.Pointer(&rc))); ok == 0 || rc.right-rc.left < 400 || rc.bottom-rc.top < 300 {
		w, _, _ := getSystemMetrics.Call(0)
		h, _, _ := getSystemMetrics.Call(1)
		rc.left, rc.top, rc.right, rc.bottom = 0, 0, int32(w), int32(h)
	}
	x, y := rc.left+(rc.right-rc.left)/6, rc.top+(rc.bottom-rc.top)/8
	o, _, e := createWindowEx.Call(wsExTopmost|wsExToolWindow, uintptr(unsafe.Pointer(class)), 0, wsPopup|wsVisible,
		uintptr(x), uintptr(y), 0, 0, 0, 0, 0, 0)
	if o == 0 {
		return 0, fmt.Errorf("file dialog: %w", e)
	}
	return o, nil
}

// enumDialog stores the visible dialog window (class #32770) in *lparam and stops. Message
// boxes of the dialog are owned by a #32770 window themselves and are skipped.
var enumDialog = syscall.NewCallback(func(h uintptr, found *uintptr) uintptr {
	owner, _, _ := getWindow.Call(h, gwOwner)
	visible, _, _ := isWindowVisible.Call(h)
	if visible != 0 && isDialog(h) && !isDialog(owner) {
		*found = h
		return 0
	}
	return 1
})

func isDialog(h uintptr) bool {
	var buf [16]uint16
	n, _, _ := getClassName.Call(h, uintptr(unsafe.Pointer(&buf[0])), uintptr(len(buf)))
	return syscall.UTF16ToString(buf[:n]) == "#32770"
}

// dialogWindow is the dialog of a thread, 0 when it is not shown (yet).
func dialogWindow(tid uintptr) uintptr {
	found := new(uintptr)
	enumThreadWindows.Call(tid, enumDialog, uintptr(unsafe.Pointer(found)))
	return *found
}
