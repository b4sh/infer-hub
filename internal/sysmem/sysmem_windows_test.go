package sysmem

import (
	"bufio"
	"fmt"
	"io"
	"os"
	"os/exec"
	"runtime"
	"strconv"
	"strings"
	"testing"
)

func TestHost(t *testing.T) {
	h, err := Host()
	if err != nil {
		t.Fatal(err)
	}
	if h.TotalMiB <= 0 {
		t.Fatalf("total %d MiB", h.TotalMiB)
	}
	if h.AvailMiB < 0 || h.AvailMiB > h.TotalMiB {
		t.Fatalf("avail %d MiB, total %d MiB", h.AvailMiB, h.TotalMiB)
	}
	if h.UsedMiB() != h.TotalMiB-h.AvailMiB {
		t.Fatalf("used %d", h.UsedMiB())
	}

	out, err := exec.Command("powershell", "-NoProfile", "-NonInteractive", "-Command",
		"(Get-CimInstance Win32_OperatingSystem).TotalVisibleMemorySize").Output()
	if err != nil {
		t.Skipf("powershell / CIM not available: %v", err)
	}
	kib, err := strconv.ParseInt(strings.TrimSpace(string(out)), 10, 64)
	if err != nil {
		t.Fatalf("parse %q: %v", out, err)
	}
	want := kib / 1024
	diff := h.TotalMiB - want
	if diff < 0 {
		diff = -diff
	}
	if diff*100 > want {
		t.Fatalf("total %d MiB, CIM %d MiB (> 1 %% apart)", h.TotalMiB, want)
	}
	t.Logf("total %d MiB, avail %d MiB, CIM total %d MiB", h.TotalMiB, h.AvailMiB, want)
}

const allocMiB = 200

// TestHelperAlloc is the child process of TestTreeWorkingSet: it allocates and touches
// allocMiB, prints "ready" and waits until stdin closes.
func TestHelperAlloc(t *testing.T) {
	if os.Getenv("SYSMEM_HELPER_ALLOC") != "1" {
		t.Skip("helper process only")
	}
	buf := make([]byte, allocMiB<<20)
	for i := 0; i < len(buf); i += 4096 {
		buf[i] = 1
	}
	fmt.Println("ready")
	io.Copy(io.Discard, os.Stdin)
	runtime.KeepAlive(buf)
}

func TestTreeWorkingSet(t *testing.T) {
	cmd := exec.Command(os.Args[0], "-test.run=^TestHelperAlloc$", "-test.v")
	cmd.Env = append(os.Environ(), "SYSMEM_HELPER_ALLOC=1")
	stdin, err := cmd.StdinPipe()
	if err != nil {
		t.Fatal(err)
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		t.Fatal(err)
	}
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	defer func() { stdin.Close(); cmd.Wait() }()
	sc := bufio.NewScanner(stdout)
	ready := false
	for sc.Scan() {
		if strings.TrimSpace(sc.Text()) == "ready" {
			ready = true
			break
		}
	}
	if !ready {
		t.Fatal("helper did not report ready")
	}
	go io.Copy(io.Discard, stdout)

	self, err := TreeWorkingSet(os.Getpid())
	if err != nil {
		t.Fatal(err)
	}
	child, err := TreeWorkingSet(cmd.Process.Pid)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("tree of test process %d MiB, child alone %d MiB", self, child)
	if child < allocMiB {
		t.Fatalf("child tree %d MiB < %d MiB", child, allocMiB)
	}
	if self < child {
		t.Fatalf("tree of test process %d MiB < child %d MiB", self, child)
	}
}

func TestTreeWorkingSetMissingPID(t *testing.T) {
	// PIDs are multiples of 4; this one is never handed out.
	if _, err := TreeWorkingSet(0x7FFFFFFD); err == nil {
		t.Fatal("want error for a missing PID")
	}
	if _, err := TreeWorkingSet(0); err == nil {
		t.Fatal("want error for pid 0")
	}
}
