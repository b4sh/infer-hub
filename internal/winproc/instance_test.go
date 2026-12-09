package winproc

import (
	"os"
	"os/exec"
	"strings"
	"testing"
)

func TestMutexName(t *testing.T) {
	a, b := MutexName(`C:\Users\X\.config\infer-hub`), MutexName(`c:\users\x\.CONFIG\infer-hub\`)
	if a != b || !strings.HasPrefix(a, `Local\infer-hub-`) || len(a) != len(`Local\infer-hub-`)+16 {
		t.Fatalf("%q %q", a, b)
	}
	if a == MutexName(`C:\other`) {
		t.Fatal("different dirs share a name")
	}
}

func TestAcquireMutex(t *testing.T) {
	name := MutexName(t.TempDir())
	m, err := AcquireMutex(name)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := AcquireMutex(name); err != ErrRunning {
		t.Fatalf("second acquire: %v", err)
	}
	m.Release()
	m2, err := AcquireMutex(name)
	if err != nil {
		t.Fatalf("after release: %v", err)
	}
	m2.Release()
}

func TestProcessAlive(t *testing.T) {
	if !ProcessAlive(os.Getpid()) {
		t.Fatal("this process not alive")
	}
	cmd := HideWindow(exec.Command("cmd", "/c", "exit"))
	if err := cmd.Run(); err != nil {
		t.Fatal(err)
	}
	if ProcessAlive(cmd.Process.Pid) {
		t.Fatalf("exited process %d alive", cmd.Process.Pid)
	}
	if ProcessAlive(0) || ProcessAlive(-1) {
		t.Fatal("pid <= 0 alive")
	}
}

func TestProcesses(t *testing.T) {
	ps, err := Processes()
	if err != nil {
		t.Fatal(err)
	}
	self := os.Getpid()
	for _, p := range ps {
		if p.PID == self {
			if p.ParentPID != os.Getppid() || !strings.HasSuffix(strings.ToLower(p.Image), ".exe") {
				t.Fatalf("%+v (ppid %d)", p, os.Getppid())
			}
			return
		}
	}
	t.Fatalf("own PID %d not in %d processes", self, len(ps))
}
