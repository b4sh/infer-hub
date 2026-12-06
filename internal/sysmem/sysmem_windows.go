package sysmem

import (
	"fmt"
	"syscall"
	"unsafe"
)

var (
	kernel32                 = syscall.NewLazyDLL("kernel32.dll")
	procGlobalMemoryStatusEx = kernel32.NewProc("GlobalMemoryStatusEx")
	psapi                    = syscall.NewLazyDLL("psapi.dll")
	procGetProcessMemoryInfo = psapi.NewProc("GetProcessMemoryInfo")
)

const processQueryLimitedInformation = 0x1000

// memoryStatusEx is MEMORYSTATUSEX.
type memoryStatusEx struct {
	Length               uint32
	MemoryLoad           uint32
	TotalPhys            uint64
	AvailPhys            uint64
	TotalPageFile        uint64
	AvailPageFile        uint64
	TotalVirtual         uint64
	AvailVirtual         uint64
	AvailExtendedVirtual uint64
}

// Host returns total and available physical memory (GlobalMemoryStatusEx).
func Host() (HostMem, error) {
	var ms memoryStatusEx
	ms.Length = uint32(unsafe.Sizeof(ms))
	r, _, err := procGlobalMemoryStatusEx.Call(uintptr(unsafe.Pointer(&ms)))
	if r == 0 {
		return HostMem{}, err
	}
	return HostMem{TotalMiB: int64(ms.TotalPhys / mib), AvailMiB: int64(ms.AvailPhys / mib)}, nil
}

// processMemoryCounters is PROCESS_MEMORY_COUNTERS.
type processMemoryCounters struct {
	Cb                         uint32
	PageFaultCount             uint32
	PeakWorkingSetSize         uintptr
	WorkingSetSize             uintptr
	QuotaPeakPagedPoolUsage    uintptr
	QuotaPagedPoolUsage        uintptr
	QuotaPeakNonPagedPoolUsage uintptr
	QuotaNonPagedPoolUsage     uintptr
	PagefileUsage              uintptr
	PeakPagefileUsage          uintptr
}

// snapshot lists all processes with their parent PIDs (CreateToolhelp32Snapshot).
func snapshot() ([]procEntry, error) {
	h, err := syscall.CreateToolhelp32Snapshot(syscall.TH32CS_SNAPPROCESS, 0)
	if err != nil {
		return nil, fmt.Errorf("sysmem: process snapshot: %w", err)
	}
	defer syscall.CloseHandle(h)
	var pe syscall.ProcessEntry32
	pe.Size = uint32(unsafe.Sizeof(pe))
	var out []procEntry
	for err = syscall.Process32First(h, &pe); err == nil; err = syscall.Process32Next(h, &pe) {
		out = append(out, procEntry{PID: pe.ProcessID, ParentPID: pe.ParentProcessID})
	}
	if err != syscall.ERROR_NO_MORE_FILES {
		return nil, fmt.Errorf("sysmem: process snapshot: %w", err)
	}
	return out, nil
}

// workingSet returns one process's working set in bytes (GetProcessMemoryInfo).
func workingSet(pid uint32) (uint64, error) {
	h, err := syscall.OpenProcess(processQueryLimitedInformation, false, pid)
	if err != nil {
		return 0, err
	}
	defer syscall.CloseHandle(h)
	var pmc processMemoryCounters
	pmc.Cb = uint32(unsafe.Sizeof(pmc))
	r, _, err := procGetProcessMemoryInfo.Call(uintptr(h), uintptr(unsafe.Pointer(&pmc)), uintptr(pmc.Cb))
	if r == 0 {
		return 0, err
	}
	return uint64(pmc.WorkingSetSize), nil
}

// TreeWorkingSet returns the working set in MiB of pid plus all its descendants. Descendants
// that exit or deny access during the walk are skipped; pid itself missing from the snapshot
// or unreadable is an error.
func TreeWorkingSet(pid int) (int64, error) {
	if pid <= 0 {
		return 0, fmt.Errorf("sysmem: invalid pid %d", pid)
	}
	procs, err := snapshot()
	if err != nil {
		return 0, err
	}
	root := uint32(pid)
	found := false
	for _, p := range procs {
		if p.PID == root {
			found = true
			break
		}
	}
	if !found {
		return 0, fmt.Errorf("sysmem: process %d not found", pid)
	}
	total, err := workingSet(root)
	if err != nil {
		return 0, fmt.Errorf("sysmem: process %d: %w", pid, err)
	}
	for _, c := range descendants(root, procs) {
		if ws, err := workingSet(c); err == nil {
			total += ws
		}
	}
	return int64(total / mib), nil
}
