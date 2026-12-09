package winproc

import (
	"fmt"
	"syscall"
	"unsafe"
)

// Process is one row of a process snapshot.
type Process struct {
	PID, ParentPID int
	Image          string // e.g. "python.exe"
}

// Processes lists all processes with their parent PIDs and image names
// (CreateToolhelp32Snapshot).
func Processes() ([]Process, error) {
	h, err := syscall.CreateToolhelp32Snapshot(syscall.TH32CS_SNAPPROCESS, 0)
	if err != nil {
		return nil, fmt.Errorf("process snapshot: %w", err)
	}
	defer syscall.CloseHandle(h)
	var pe syscall.ProcessEntry32
	pe.Size = uint32(unsafe.Sizeof(pe))
	var out []Process
	for err = syscall.Process32First(h, &pe); err == nil; err = syscall.Process32Next(h, &pe) {
		out = append(out, Process{PID: int(pe.ProcessID), ParentPID: int(pe.ParentProcessID),
			Image: syscall.UTF16ToString(pe.ExeFile[:])})
	}
	if err != syscall.ERROR_NO_MORE_FILES {
		return nil, fmt.Errorf("process snapshot: %w", err)
	}
	return out, nil
}
