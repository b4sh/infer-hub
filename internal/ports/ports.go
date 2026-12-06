// Package ports checks whether a local TCP port is free and which process listens on it
// (Windows `netstat -ano` / `tasklist`).
package ports

import (
	"context"
	"encoding/csv"
	"fmt"
	"net"
	"os/exec"
	"strconv"
	"strings"
	"time"

	"infer-hub/internal/winproc"
)

// Host is the address everything binds to.
const Host = "127.0.0.1"

// IsFree reports whether nothing listens on 127.0.0.1:port and it can be bound. A listener on
// 0.0.0.0 may not block a bind to 127.0.0.1 on Windows, so a connect is tried first.
func IsFree(port int) bool {
	addr := net.JoinHostPort(Host, strconv.Itoa(port))
	if c, err := net.DialTimeout("tcp", addr, 500*time.Millisecond); err == nil {
		c.Close()
		return false
	}
	l, err := net.Listen("tcp", addr)
	if err != nil {
		return false
	}
	l.Close()
	return true
}

// Owner is the process listening on a port.
type Owner struct {
	PID   int    `json:"pid"`
	Image string `json:"image"` // e.g. "ninfer-serve.exe"; empty when tasklist does not know the PID
}

// ParseNetstat returns the PID listening on port from `netstat -ano` output (IPv4 or IPv6
// rows), or 0.
func ParseNetstat(text string, port int) int {
	for _, line := range strings.Split(text, "\n") {
		cols := strings.Fields(line)
		if len(cols) < 5 || cols[0] != "TCP" || cols[3] != "LISTENING" {
			continue
		}
		local := cols[1]
		p, err := strconv.Atoi(local[strings.LastIndexByte(local, ':')+1:])
		if err != nil || p != port {
			continue
		}
		if pid, err := strconv.Atoi(cols[4]); err == nil {
			return pid
		}
	}
	return 0
}

// ParseTasklistCSV returns the image name from `tasklist /FO CSV /NH` output, or "".
func ParseTasklistCSV(text string) string {
	r := csv.NewReader(strings.NewReader(text))
	r.FieldsPerRecord = -1
	rec, err := r.Read()
	if err != nil || len(rec) < 2 {
		return ""
	}
	if _, err := strconv.Atoi(rec[1]); err != nil {
		return ""
	}
	return rec[0]
}

func output(ctx context.Context, name string, args ...string) (string, error) {
	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	out, err := winproc.HideWindow(exec.CommandContext(ctx, name, args...)).Output()
	if err != nil {
		return "", fmt.Errorf("%s: %w", name, err)
	}
	return string(out), nil
}

// FindOwner returns the process listening on port, or nil when there is none.
func FindOwner(ctx context.Context, port int) (*Owner, error) {
	ns, err := output(ctx, "netstat", "-ano", "-p", "TCP")
	if err != nil {
		return nil, err
	}
	pid := ParseNetstat(ns, port)
	if pid == 0 {
		ns6, err := output(ctx, "netstat", "-ano", "-p", "TCPv6")
		if err != nil {
			return nil, err
		}
		if pid = ParseNetstat(ns6, port); pid == 0 {
			return nil, nil
		}
	}
	tl, err := output(ctx, "tasklist", "/FI", "PID eq "+strconv.Itoa(pid), "/FO", "CSV", "/NH")
	if err != nil {
		return nil, err
	}
	return &Owner{PID: pid, Image: ParseTasklistCSV(tl)}, nil
}
