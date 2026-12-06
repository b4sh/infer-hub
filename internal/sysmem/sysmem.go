// Package sysmem reads host memory figures for the Monitor's Memory tile (SPEC §5.2, §5.3,
// Stage 25). Windows only, through kernel32 / psapi via syscall (no cgo); other platforms
// return ErrUnsupported.
package sysmem

import "errors"

// ErrUnsupported is returned on platforms without an implementation.
var ErrUnsupported = errors.New("sysmem: not supported on this platform")

// HostMem is the host's physical memory in MiB.
type HostMem struct {
	TotalMiB int64 `json:"totalMiB"`
	AvailMiB int64 `json:"availMiB"`
}

// UsedMiB is TotalMiB − AvailMiB.
func (h HostMem) UsedMiB() int64 { return h.TotalMiB - h.AvailMiB }

const mib = 1 << 20

// procEntry is one row of a process snapshot: a PID and its parent PID.
type procEntry struct {
	PID, ParentPID uint32
}

// descendants returns all processes below pid in procs (children, grandchildren, …), in
// breadth-first order, without pid itself. Parent links can form loops when a PID is reused
// (a process whose recorded parent exited and whose PID now belongs to its own descendant);
// every PID is visited at most once, so the walk always ends.
func descendants(pid uint32, procs []procEntry) []uint32 {
	children := make(map[uint32][]uint32)
	for _, p := range procs {
		if p.PID == p.ParentPID {
			continue
		}
		children[p.ParentPID] = append(children[p.ParentPID], p.PID)
	}
	seen := map[uint32]bool{pid: true}
	var out []uint32
	queue := []uint32{pid}
	for len(queue) > 0 {
		cur := queue[0]
		queue = queue[1:]
		for _, c := range children[cur] {
			if seen[c] {
				continue
			}
			seen[c] = true
			out = append(out, c)
			queue = append(queue, c)
		}
	}
	return out
}
