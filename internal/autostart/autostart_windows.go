package autostart

import (
	"errors"
	"syscall"
	"unsafe"
)

const runKey = `Software\Microsoft\Windows\CurrentVersion\Run`

var (
	advapi32          = syscall.NewLazyDLL("advapi32.dll")
	procRegSetValueEx = advapi32.NewProc("RegSetValueExW")
	procRegDeleteVal  = advapi32.NewProc("RegDeleteValueW")
)

// Registry is the value Name under HKCU\Software\Microsoft\Windows\CurrentVersion\Run.
type Registry struct{ Name string }

func open(access uint32) (syscall.Handle, error) {
	var k syscall.Handle
	p, _ := syscall.UTF16PtrFromString(runKey)
	if err := syscall.RegOpenKeyEx(syscall.HKEY_CURRENT_USER, p, 0, access, &k); err != nil {
		return 0, errors.New(`cannot open HKCU\` + runKey + ": " + err.Error())
	}
	return k, nil
}

func (r Registry) Get() (string, bool, error) {
	k, err := open(syscall.KEY_QUERY_VALUE)
	if err != nil {
		return "", false, err
	}
	defer syscall.RegCloseKey(k)
	name, _ := syscall.UTF16PtrFromString(r.Name)
	var typ, n uint32
	if err := syscall.RegQueryValueEx(k, name, nil, &typ, nil, &n); err != nil {
		if err == syscall.ERROR_FILE_NOT_FOUND {
			return "", false, nil
		}
		return "", false, err
	}
	if typ != syscall.REG_SZ && typ != syscall.REG_EXPAND_SZ {
		return "", true, nil
	}
	buf := make([]uint16, n/2+1)
	n = uint32(len(buf) * 2)
	if err := syscall.RegQueryValueEx(k, name, nil, &typ, (*byte)(unsafe.Pointer(&buf[0])), &n); err != nil {
		return "", false, err
	}
	return syscall.UTF16ToString(buf), true, nil
}

func (r Registry) Set(cmd string) error {
	k, err := open(syscall.KEY_SET_VALUE)
	if err != nil {
		return err
	}
	defer syscall.RegCloseKey(k)
	name, _ := syscall.UTF16PtrFromString(r.Name)
	data, err := syscall.UTF16FromString(cmd)
	if err != nil {
		return err
	}
	if rc, _, _ := procRegSetValueEx.Call(uintptr(k), uintptr(unsafe.Pointer(name)), 0, syscall.REG_SZ,
		uintptr(unsafe.Pointer(&data[0])), uintptr(len(data)*2)); rc != 0 {
		return errors.New("cannot write the Run value: " + syscall.Errno(rc).Error())
	}
	return nil
}

func (r Registry) Delete() error {
	k, err := open(syscall.KEY_SET_VALUE)
	if err != nil {
		return err
	}
	defer syscall.RegCloseKey(k)
	name, _ := syscall.UTF16PtrFromString(r.Name)
	if rc, _, _ := procRegDeleteVal.Call(uintptr(k), uintptr(unsafe.Pointer(name))); rc != 0 && syscall.Errno(rc) != syscall.ERROR_FILE_NOT_FOUND {
		return errors.New("cannot delete the Run value: " + syscall.Errno(rc).Error())
	}
	return nil
}
