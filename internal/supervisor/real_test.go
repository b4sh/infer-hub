//go:build e2e

package supervisor

// Stage 5: the supervisor starts and stops the real ninfer-serve. Needs env NINFER_SERVE and
// NINFER_MODELS (optional NINFER_MODEL); no other ninfer-serve may be running.
//
//	go test -tags e2e -run TestRealStartStop -v ./internal/supervisor/

import (
	"os"
	"path/filepath"
	"testing"
	"time"

	"infer-hub/internal/config"
	"infer-hub/internal/ports"
	"infer-hub/internal/testsrv"
)

func TestRealStartStop(t *testing.T) {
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
	sup := New(Options{ServeExe: serve, OnEvent: func(e Event) {
		if e.Type == EvLog {
			t.Log(e.Line)
		}
	}})
	port := testsrv.FreePort(t)
	req := Request{Profile: config.DefaultProfile("e2e-default", model), ModelsDir: modelsDir,
		IniPath: filepath.Join(t.TempDir(), "e2e.ini"), Port: port, Timeout: 120 * time.Second}
	t.Cleanup(sup.Stop)
	res, err := sup.Start(req)
	if err != nil {
		t.Fatal(err)
	}
	if st := sup.Status(); res.Context != 16384 || st.Run.KVTokens != 16384 {
		t.Fatalf("%+v %+v", res, st.Run)
	}
	sup.Stop()
	if !ports.IsFree(port) || sup.State() != Stopped {
		t.Fatal("not stopped")
	}
}
