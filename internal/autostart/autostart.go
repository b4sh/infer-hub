// Package autostart keeps the app's "Start with Windows" entry: a value under the current user's
// Run key (SPEC §5, Stage 35).
package autostart

import (
	"strings"
)

// ValueName is the Run value the app uses.
const ValueName = "infer-hub"

// Store reads and writes one Run value.
type Store interface {
	Get() (cmd string, ok bool, err error) // ok = the value exists
	Set(cmd string) error
	Delete() error // no error when the value is absent
}

// Command is the command line that starts exe; configDir "" (the default dir) adds no flag.
func Command(exe, configDir string) string {
	c := quote(exe)
	if configDir != "" {
		c += " --config-dir " + quote(configDir)
	}
	return c
}

// quote wraps s in double quotes; trailing backslashes are doubled so the closing quote is not
// escaped (CommandLineToArgvW rules).
func quote(s string) string {
	t := strings.TrimRight(s, `\`)
	return `"` + t + strings.Repeat(`\`, 2*(len(s)-len(t))) + `"`
}

// Exe returns the program a command line starts: its first argument, unquoted.
func Exe(cmd string) string {
	cmd = strings.TrimLeft(cmd, " \t")
	if strings.HasPrefix(cmd, `"`) {
		if end := strings.Index(cmd[1:], `"`); end >= 0 {
			return cmd[1 : 1+end]
		}
		return cmd[1:]
	}
	if i := strings.IndexAny(cmd, " \t"); i >= 0 {
		return cmd[:i]
	}
	return cmd
}

// SameExe tells whether cmd starts exe (case-insensitive, as Windows paths are).
func SameExe(cmd, exe string) bool {
	return strings.EqualFold(strings.ReplaceAll(Exe(cmd), "/", `\`), strings.ReplaceAll(exe, "/", `\`))
}
