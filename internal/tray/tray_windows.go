package tray

import (
	"encoding/binary"
	"errors"
	"runtime"
	"sync"
	"syscall"
	"time"
	"unsafe"
)

var (
	user32  = syscall.NewLazyDLL("user32.dll")
	shell32 = syscall.NewLazyDLL("shell32.dll")
	kernel  = syscall.NewLazyDLL("kernel32.dll")

	pRegisterClassExW         = user32.NewProc("RegisterClassExW")
	pCreateWindowExW          = user32.NewProc("CreateWindowExW")
	pDefWindowProcW           = user32.NewProc("DefWindowProcW")
	pDestroyWindow            = user32.NewProc("DestroyWindow")
	pGetMessageW              = user32.NewProc("GetMessageW")
	pTranslateMessage         = user32.NewProc("TranslateMessage")
	pDispatchMessageW         = user32.NewProc("DispatchMessageW")
	pPostMessageW             = user32.NewProc("PostMessageW")
	pPostQuitMessage          = user32.NewProc("PostQuitMessage")
	pRegisterWindowMessageW   = user32.NewProc("RegisterWindowMessageW")
	pCreatePopupMenu          = user32.NewProc("CreatePopupMenu")
	pAppendMenuW              = user32.NewProc("AppendMenuW")
	pSetMenuDefaultItem       = user32.NewProc("SetMenuDefaultItem")
	pTrackPopupMenu           = user32.NewProc("TrackPopupMenu")
	pDestroyMenu              = user32.NewProc("DestroyMenu")
	pGetCursorPos             = user32.NewProc("GetCursorPos")
	pSetForegroundWindow      = user32.NewProc("SetForegroundWindow")
	pCreateIconFromResourceEx = user32.NewProc("CreateIconFromResourceEx")
	pDestroyIcon              = user32.NewProc("DestroyIcon")
	pGetSystemMetrics         = user32.NewProc("GetSystemMetrics")
	pGetDoubleClickTime       = user32.NewProc("GetDoubleClickTime")
	pMessageBoxW              = user32.NewProc("MessageBoxW")
	pSetDpiAwarenessContext   = user32.NewProc("SetProcessDpiAwarenessContext")
	pShellNotifyIconW         = shell32.NewProc("Shell_NotifyIconW")
	pShellExecuteW            = shell32.NewProc("ShellExecuteW")
	pGetModuleHandleW         = kernel.NewProc("GetModuleHandleW")
)

const (
	wmDestroy          = 0x0002
	wmClose            = 0x0010
	wmQueryEndSession  = 0x0011
	wmEndSession       = 0x0016
	wmNull             = 0x0000
	wmLButtonUp        = 0x0202
	wmRButtonUp        = 0x0205
	wmContextMenu      = 0x007B
	wmApp              = 0x8000
	wmTrayCallback     = wmApp + 1
	wmTrayUpdate       = wmApp + 2
	nimAdd             = 0
	nimModify          = 1
	nimDelete          = 2
	nifMessage         = 0x1
	nifIcon            = 0x2
	nifTip             = 0x4
	nifInfo            = 0x10
	niifInfo           = 0x1
	niifError          = 0x3
	mfString           = 0x0
	mfGrayed           = 0x1
	mfChecked          = 0x8
	mfSeparator        = 0x800
	tpmRightButton     = 0x2
	tpmReturnCmd       = 0x100
	tpmNoNotify        = 0x80
	smCxSmIcon         = 49
	mbIconError        = 0x10
	mbIconInfo         = 0x40
	mbSetForeground    = 0x10000
	swShowNormal       = 1
	dpiPerMonitorAware = ^uintptr(3) // DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 (-4)
)

type wndClassEx struct {
	size       uint32
	style      uint32
	wndProc    uintptr
	clsExtra   int32
	wndExtra   int32
	instance   uintptr
	icon       uintptr
	cursor     uintptr
	background uintptr
	menuName   *uint16
	className  *uint16
	iconSm     uintptr
}

type notifyIconData struct {
	size            uint32
	wnd             uintptr
	id              uint32
	flags           uint32
	callbackMessage uint32
	icon            uintptr
	tip             [128]uint16
	state           uint32
	stateMask       uint32
	info            [256]uint16
	version         uint32
	infoTitle       [64]uint16
	infoFlags       uint32
	guidItem        [16]byte
	balloonIcon     uintptr
}

type msg struct {
	hwnd    uintptr
	message uint32
	wParam  uintptr
	lParam  uintptr
	time    uint32
	pt      struct{ x, y int32 }
	private uint32
}

// Options configure the icon.
type Options struct {
	Icon       []byte        // .ico file
	ActiveIcon []byte        // .ico shown after SetActive(true); Icon when empty
	Tooltip    string        // initial hover text
	Menu       func() []Item // called each time the menu opens
	OnClick    func()        // left click (debounced against double clicks)
	Action     func(Action)  // menu command; called on its own goroutine
	EndSession func()        // logoff / shutdown; must return when the app has stopped
}

// Tray is a running icon.
type Tray struct {
	opt        Options
	hwnd       uintptr
	icon       uintptr
	iconActive uintptr
	taskbarMsg uintptr
	mu         sync.Mutex
	tip        string
	active     bool
	infoTitle  string
	info       string
	infoErr    bool
	lastClick  time.Time
	done       chan struct{}
	closeOnce  sync.Once
}

var (
	current   *Tray // one icon per process
	currentMu sync.Mutex
	wndProcCB = syscall.NewCallback(wndProc)
	classOnce sync.Once
	classErr  error
	className = utf16("infer-hub-tray")
)

func utf16(s string) *uint16 { p, _ := syscall.UTF16PtrFromString(s); return p }

func copyUTF16(dst []uint16, s string) {
	u, _ := syscall.UTF16FromString(s)
	if len(u) > len(dst) {
		u = u[:len(dst)]
		u[len(u)-1] = 0
	}
	copy(dst, u)
}

// SetDPIAware makes menus and message boxes sharp on scaled displays (ignored when unsupported).
func SetDPIAware() {
	if pSetDpiAwarenessContext.Find() == nil {
		pSetDpiAwarenessContext.Call(dpiPerMonitorAware)
	}
}

// New shows the icon. Its window and message loop run on their own locked OS thread.
func New(opt Options) (*Tray, error) {
	currentMu.Lock()
	if current != nil {
		currentMu.Unlock()
		return nil, errors.New("tray: already running")
	}
	t := &Tray{opt: opt, tip: opt.Tooltip, done: make(chan struct{})}
	current = t
	currentMu.Unlock()
	started := make(chan error, 1)
	go t.loop(started)
	if err := <-started; err != nil {
		currentMu.Lock()
		current = nil
		currentMu.Unlock()
		return nil, err
	}
	return t, nil
}

func (t *Tray) loop(started chan<- error) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	defer close(t.done)
	inst, _, _ := pGetModuleHandleW.Call(0)
	classOnce.Do(func() {
		wc := wndClassEx{wndProc: wndProcCB, instance: inst, className: className}
		wc.size = uint32(unsafe.Sizeof(wc))
		if r, _, err := pRegisterClassExW.Call(uintptr(unsafe.Pointer(&wc))); r == 0 {
			classErr = err
		}
	})
	if classErr != nil {
		started <- classErr
		return
	}
	// a hidden top-level window: message-only windows get neither TaskbarCreated nor end-session
	hwnd, _, err := pCreateWindowExW.Call(0, uintptr(unsafe.Pointer(className)), uintptr(unsafe.Pointer(utf16("infer-hub"))),
		0, 0, 0, 0, 0, 0, 0, inst, 0)
	if hwnd == 0 {
		started <- err
		return
	}
	t.hwnd = hwnd
	t.taskbarMsg, _, _ = pRegisterWindowMessageW.Call(uintptr(unsafe.Pointer(utf16("TaskbarCreated"))))
	t.icon = loadIcon(t.opt.Icon)
	t.iconActive = loadIcon(t.opt.ActiveIcon)
	if err := t.notify(nimAdd); err != nil {
		pDestroyWindow.Call(hwnd)
		started <- err
		return
	}
	started <- nil
	var m msg
	for {
		r, _, _ := pGetMessageW.Call(uintptr(unsafe.Pointer(&m)), 0, 0, 0)
		if int32(r) <= 0 {
			break
		}
		pTranslateMessage.Call(uintptr(unsafe.Pointer(&m)))
		pDispatchMessageW.Call(uintptr(unsafe.Pointer(&m)))
	}
	for _, h := range []uintptr{t.icon, t.iconActive} {
		if h != 0 {
			pDestroyIcon.Call(h)
		}
	}
	currentMu.Lock()
	current = nil
	currentMu.Unlock()
}

// notify adds / modifies the icon with the current tooltip and pending balloon.
func (t *Tray) notify(op uintptr) error {
	var d notifyIconData
	d.size = uint32(unsafe.Sizeof(d))
	d.wnd = t.hwnd
	d.id = 1
	d.flags = nifMessage | nifIcon | nifTip
	d.callbackMessage = wmTrayCallback
	t.mu.Lock()
	d.icon = t.icon
	if t.active && t.iconActive != 0 {
		d.icon = t.iconActive
	}
	copyUTF16(d.tip[:], t.tip)
	if t.info != "" && op == nimModify {
		d.flags |= nifInfo
		copyUTF16(d.info[:], t.info)
		copyUTF16(d.infoTitle[:], t.infoTitle)
		d.infoFlags = niifInfo
		if t.infoErr {
			d.infoFlags = niifError
		}
		t.info = ""
	}
	t.mu.Unlock()
	if op == nimDelete {
		d.flags = 0
	}
	if r, _, err := pShellNotifyIconW.Call(op, uintptr(unsafe.Pointer(&d))); r == 0 {
		return errors.New("tray: Shell_NotifyIcon failed: " + err.Error())
	}
	return nil
}

// SetTooltip changes the hover text.
func (t *Tray) SetTooltip(s string) {
	t.mu.Lock()
	t.tip = s
	t.mu.Unlock()
	pPostMessageW.Call(t.hwnd, wmTrayUpdate, 0, 0)
}

// SetActive switches between the idle icon and ActiveIcon.
func (t *Tray) SetActive(on bool) {
	t.mu.Lock()
	changed := t.active != on
	t.active = on
	t.mu.Unlock()
	if changed {
		pPostMessageW.Call(t.hwnd, wmTrayUpdate, 0, 0)
	}
}

// Notify shows a balloon / toast next to the icon.
func (t *Tray) Notify(title, text string, isErr bool) {
	t.mu.Lock()
	t.infoTitle, t.info, t.infoErr = title, text, isErr
	t.mu.Unlock()
	pPostMessageW.Call(t.hwnd, wmTrayUpdate, 0, 0)
}

// Close removes the icon and ends the message loop without waiting; Done tells when it ended.
func (t *Tray) Close() {
	t.closeOnce.Do(func() { pPostMessageW.Call(t.hwnd, wmClose, 0, 0) })
}

// Done is closed when the message loop has ended.
func (t *Tray) Done() <-chan struct{} { return t.done }

func wndProc(hwnd, m, wp, lp uintptr) uintptr {
	currentMu.Lock()
	t := current
	currentMu.Unlock()
	if t == nil || t.hwnd != hwnd {
		r, _, _ := pDefWindowProcW.Call(hwnd, m, wp, lp)
		return r
	}
	switch {
	case m == wmTrayCallback:
		switch lp & 0xFFFF {
		case wmLButtonUp:
			dbl, _, _ := pGetDoubleClickTime.Call()
			if now := time.Now(); now.Sub(t.lastClick) > time.Duration(dbl)*time.Millisecond {
				t.lastClick = now
				if t.opt.OnClick != nil {
					go t.opt.OnClick()
				}
			}
		case wmRButtonUp, wmContextMenu:
			t.showMenu()
		}
		return 0
	case m == wmTrayUpdate:
		t.notify(nimModify)
		return 0
	case t.taskbarMsg != 0 && m == t.taskbarMsg: // Explorer restarted
		t.notify(nimAdd)
		return 0
	case m == wmQueryEndSession:
		return 1
	case m == wmEndSession:
		if wp != 0 && t.opt.EndSession != nil {
			t.opt.EndSession()
		}
		return 0
	case m == wmClose:
		t.notify(nimDelete)
		pDestroyWindow.Call(hwnd)
		return 0
	case m == wmDestroy:
		pPostQuitMessage.Call(0)
		return 0
	}
	r, _, _ := pDefWindowProcW.Call(hwnd, m, wp, lp)
	return r
}

func (t *Tray) showMenu() {
	if t.opt.Menu == nil {
		return
	}
	items := t.opt.Menu()
	menu, _, _ := pCreatePopupMenu.Call()
	if menu == 0 {
		return
	}
	defer pDestroyMenu.Call(menu)
	for i, it := range items {
		if it.Separator {
			pAppendMenuW.Call(menu, mfSeparator, 0, 0)
			continue
		}
		flags := uintptr(mfString)
		if it.Checked {
			flags |= mfChecked
		}
		if it.Disabled {
			flags |= mfGrayed
		}
		pAppendMenuW.Call(menu, flags, uintptr(i+1), uintptr(unsafe.Pointer(utf16(it.Label))))
		if it.Default {
			pSetMenuDefaultItem.Call(menu, uintptr(i+1), 0)
		}
	}
	var pt struct{ x, y int32 }
	pGetCursorPos.Call(uintptr(unsafe.Pointer(&pt)))
	pSetForegroundWindow.Call(t.hwnd) // otherwise the menu does not close on an outside click
	cmd, _, _ := pTrackPopupMenu.Call(menu, tpmRightButton|tpmReturnCmd|tpmNoNotify,
		uintptr(pt.x), uintptr(pt.y), 0, t.hwnd, 0)
	pPostMessageW.Call(t.hwnd, wmNull, 0, 0)
	if cmd == 0 || int(cmd) > len(items) {
		return
	}
	it := items[cmd-1]
	if it.Disabled || it.Action.Kind == None || t.opt.Action == nil {
		return
	}
	go t.opt.Action(it.Action)
}

// loadIcon picks the image closest to the small-icon size from an .ico file (PNG or BMP
// entries both work with CreateIconFromResourceEx).
func loadIcon(ico []byte) uintptr {
	if len(ico) < 6 {
		return 0
	}
	n := int(binary.LittleEndian.Uint16(ico[4:]))
	want, _, _ := pGetSystemMetrics.Call(smCxSmIcon)
	best, bestW := -1, 0
	for i := 0; i < n; i++ {
		e := ico[6+16*i:]
		if len(e) < 16 {
			break
		}
		w := int(e[0])
		if w == 0 {
			w = 256
		}
		better := best < 0 ||
			(bestW < int(want) && w > bestW) ||
			(w >= int(want) && w < bestW)
		if better {
			best, bestW = i, w
		}
	}
	if best < 0 {
		return 0
	}
	e := ico[6+16*best:]
	size := binary.LittleEndian.Uint32(e[8:])
	off := binary.LittleEndian.Uint32(e[12:])
	if uint64(off)+uint64(size) > uint64(len(ico)) {
		return 0
	}
	data := ico[off : off+size]
	h, _, _ := pCreateIconFromResourceEx.Call(uintptr(unsafe.Pointer(&data[0])), uintptr(size), 1, 0x00030000, want, want, 0)
	return h
}

// MessageBox shows a modal message (no owner window).
func MessageBox(title, text string, isErr bool) {
	flags := uintptr(mbSetForeground | mbIconInfo)
	if isErr {
		flags = mbSetForeground | mbIconError
	}
	pMessageBoxW.Call(0, uintptr(unsafe.Pointer(utf16(text))), uintptr(unsafe.Pointer(utf16(title))), flags)
}

// ShellOpen opens a file or folder with its default program.
func ShellOpen(path string) error {
	r, _, _ := pShellExecuteW.Call(0, uintptr(unsafe.Pointer(utf16("open"))), uintptr(unsafe.Pointer(utf16(path))), 0, 0, swShowNormal)
	if r <= 32 {
		return errors.New("cannot open " + path)
	}
	return nil
}
