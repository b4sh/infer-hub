// Package winproc holds Windows process helpers: hidden child processes, the single-instance
// mutex and console attach for --console (SPEC §2.1).
package winproc

import (
	"context"
	"os/exec"
	"syscall"
)

// CreateNoWindow is the CREATE_NO_WINDOW process creation flag.
const CreateNoWindow = 0x08000000

// HideWindow makes cmd start without a console window. Without it a console child of a
// GUI-subsystem parent gets a new console window of its own.
func HideWindow(cmd *exec.Cmd) *exec.Cmd {
	if cmd.SysProcAttr == nil {
		cmd.SysProcAttr = &syscall.SysProcAttr{}
	}
	cmd.SysProcAttr.CreationFlags |= CreateNoWindow
	cmd.SysProcAttr.HideWindow = true
	return cmd
}

// Command is exec.Command with HideWindow applied.
func Command(name string, args ...string) *exec.Cmd {
	return HideWindow(exec.Command(name, args...))
}

// CommandContext is exec.CommandContext with HideWindow applied.
func CommandContext(ctx context.Context, name string, args ...string) *exec.Cmd {
	return HideWindow(exec.CommandContext(ctx, name, args...))
}

// IsHidden reports whether cmd has the CREATE_NO_WINDOW flag (for tests).
func IsHidden(cmd *exec.Cmd) bool {
	return cmd.SysProcAttr != nil && cmd.SysProcAttr.CreationFlags&CreateNoWindow != 0
}
