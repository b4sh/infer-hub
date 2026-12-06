package winproc

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strings"
	"syscall"
	"testing"
)

func TestHideWindow(t *testing.T) {
	c := exec.Command("cmd")
	c.SysProcAttr = &syscall.SysProcAttr{CreationFlags: 0x10}
	HideWindow(c)
	if !IsHidden(c) || c.SysProcAttr.CreationFlags&0x10 == 0 || !c.SysProcAttr.HideWindow {
		t.Fatalf("flags %#x", c.SysProcAttr.CreationFlags)
	}
	if !IsHidden(Command("x")) || !IsHidden(CommandContext(context.Background(), "x")) {
		t.Fatal("Command / CommandContext not hidden")
	}
	if IsHidden(exec.Command("x")) {
		t.Fatal("plain command reported hidden")
	}
}

func TestHiddenChildRuns(t *testing.T) {
	out, err := Command("cmd", "/c", "echo", "hi").Output()
	if err != nil || strings.TrimSpace(string(out)) != "hi" {
		t.Fatalf("out %q err %v", out, err)
	}
}

// TestNoPlainExecCommand fails when non-test code starts a process without HideWindow.
func TestNoPlainExecCommand(t *testing.T) {
	_, self, _, _ := runtime.Caller(0)
	root := filepath.Join(filepath.Dir(self), "..", "..")
	allowed := map[string]bool{
		filepath.Join("internal", "winproc", "winproc.go"): true,
		filepath.Join("internal", "testsrv", "proc.go"):    true, // test harness
	}
	re := regexp.MustCompile(`exec\.Command(Context)?\(`)
	rundll := regexp.MustCompile(`exec\.Command\("rundll32"`) // a GUI program, opens no console
	n := 0
	for _, dir := range []string{"internal", "cmd"} {
		filepath.WalkDir(filepath.Join(root, dir), func(p string, d os.DirEntry, err error) error {
			if err != nil || d.IsDir() || !strings.HasSuffix(p, ".go") || strings.HasSuffix(p, "_test.go") {
				return err
			}
			rel, _ := filepath.Rel(root, p)
			b, _ := os.ReadFile(p)
			for i, line := range strings.Split(string(b), "\n") {
				if !re.MatchString(line) || allowed[rel] || rundll.MatchString(line) {
					continue
				}
				if !strings.Contains(line, "HideWindow(") {
					t.Errorf("%s:%d starts a process without winproc.HideWindow: %s", rel, i+1, strings.TrimSpace(line))
				}
				n++
			}
			return nil
		})
	}
	if n == 0 {
		t.Fatal("found no exec.Command calls; scan broken?")
	}
}
