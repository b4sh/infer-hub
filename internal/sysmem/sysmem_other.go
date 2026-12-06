//go:build !windows

package sysmem

// Host is not implemented outside Windows.
func Host() (HostMem, error) { return HostMem{}, ErrUnsupported }

// TreeWorkingSet is not implemented outside Windows.
func TreeWorkingSet(pid int) (int64, error) { return 0, ErrUnsupported }
