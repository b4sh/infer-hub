//go:build e2e

package launch

// Stage 2.4: the generated launch file starts the real ninfer-serve.
// Needs env NINFER_SERVE (path to ninfer-serve.exe), NINFER_MODELS (models dir) and optionally
// NINFER_MODEL (file name, default: first *.ninfer). No other ninfer-serve may be running.
//
//	go test -tags e2e -run TestRealServerStarts -v ./internal/launch/

import (
	"bufio"
	"io"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"infer-hub/internal/config"
)

func TestRealServerStarts(t *testing.T) {
	serve, modelsDir := os.Getenv("NINFER_SERVE"), os.Getenv("NINFER_MODELS")
	if serve == "" || modelsDir == "" {
		t.Skip("set NINFER_SERVE and NINFER_MODELS")
	}
	model := os.Getenv("NINFER_MODEL")
	if model == "" {
		ms, err := config.ScanModels(modelsDir)
		if err != nil || len(ms) == 0 {
			t.Fatalf("no models in %s: %v", modelsDir, err)
		}
		model = ms[0].File
	}
	p := config.DefaultProfile("e2e-default", model)
	ini := filepath.Join(t.TempDir(), "e2e.ini")
	if _, err := Write(Input{Profile: &p, ModelsDir: modelsDir, Version: "e2e", Now: time.Now()}, ini); err != nil {
		t.Fatal(err)
	}

	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	port := l.Addr().(*net.TCPAddr).Port
	l.Close()

	argv := Argv(serve, ini, port)
	cmd := exec.Command(argv[0], argv[1:]...)
	cmd.Dir = filepath.Dir(serve) // cwd = the exe's directory
	pr, pw := io.Pipe()
	cmd.Stdout, cmd.Stderr = pw, pw
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	done := make(chan struct{})
	go func() { cmd.Wait(); pw.Close() }()
	defer func() {
		exec.Command("taskkill", "/T", "/F", "/PID", strconv.Itoa(cmd.Process.Pid)).Run()
		<-done
	}()

	ready := make(chan string, 1)
	capacity := make(chan string, 1)
	go func() { // drain until the pipe closes, or the server blocks writing its log
		defer close(done)
		sc := bufio.NewScanner(pr)
		for sc.Scan() {
			line := sc.Text()
			t.Log(line)
			if strings.Contains(line, "INFO  capacity |") {
				select {
				case capacity <- line:
				default:
				}
			}
			if strings.Contains(line, "listening on http://") {
				select {
				case ready <- line:
				default:
				}
			}
		}
	}()
	select {
	case line := <-ready:
		if !strings.Contains(line, "127.0.0.1:"+strconv.Itoa(port)) {
			t.Fatalf("listening on the wrong address: %s", line)
		}
	case <-done:
		t.Fatal("ninfer-serve exited before listening")
	case <-time.After(180 * time.Second):
		t.Fatal("not ready within 180 s")
	}
	select {
	case line := <-capacity:
		if !strings.Contains(line, "KV 16,384 tokens") { // max-context from the profile
			t.Fatalf("max-context not applied: %s", line)
		}
	default:
		t.Fatal("no capacity line before listening")
	}
}
