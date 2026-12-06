package app

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"time"

	"infer-hub/internal/engine"
	"infer-hub/internal/failures"
	"infer-hub/internal/proxy"
	"infer-hub/internal/supervisor"
)

const maxWarnings = 200

func (a *App) addWarning(e supervisor.Event) {
	ev := e.Server
	line := strings.TrimSpace(strings.Join([]string{ev.Time, ev.Level, ev.Message}, " "))
	a.warnMu.Lock()
	defer a.warnMu.Unlock()
	a.warnings = append(a.warnings, failures.Warning{At: e.At, Line: line, Reason: ev.ToolMarkup.Reason})
	if n := len(a.warnings) - maxWarnings; n > 0 {
		a.warnings = append([]failures.Warning(nil), a.warnings[n:]...)
	}
}

func (a *App) recentWarnings() []failures.Warning {
	a.warnMu.Lock()
	defer a.warnMu.Unlock()
	return append([]failures.Warning(nil), a.warnings...)
}

// saveFailureLater writes the record once the server had time to log its WARN line.
func (a *App) saveFailureLater(proxyID uint64, c *proxy.Capture) {
	x := failures.Context{ProxyID: proxyID, Versions: failures.Versions{Runner: a.opt.Version}}
	eng := engine.Ninfer
	if r := a.sup.Status().Run; r != nil {
		if e := engine.ByLaunchExt(filepath.Ext(r.IniPath)); e != nil {
			eng = e
		}
		x.ProfileID, x.Args = r.ProfileID, r.Argv
		if b, err := os.ReadFile(r.IniPath); err == nil {
			x.Ini = string(b)
		}
	}
	x.Versions.Engine = eng.Name()
	if eng == engine.Ninfer {
		x.Versions.Ninfer = a.SetupState().NinferServe.Version
	}
	a.mu.Lock()
	closed := a.closed
	if !closed {
		a.pending.Add(1)
	}
	a.mu.Unlock()
	if closed {
		a.saveFailure(c, x)
		return
	}
	go func() {
		defer a.pending.Done()
		select {
		case <-time.After(a.opt.FailureDelay):
		case <-a.flushNow:
		}
		a.saveFailure(c, x)
	}()
}

func (a *App) saveFailure(c *proxy.Capture, x failures.Context) {
	x.Warnings = failures.PickWarnings(a.recentWarnings(), c.StartedAt, c.EndedAt)
	r := failures.Build(c, x)
	if err := a.fails.Save(r); err != nil {
		a.emit(SrcApp, EvFailureError, map[string]any{"message": "cannot save tool-failure record: " + err.Error()})
		return
	}
	a.emit(SrcApp, EvFailureSaved, r.Summarize())
}

// FlushFailures waits until the records of tool failures seen so far are written.
func (a *App) FlushFailures() { a.pending.Wait() }

// Failures lists the stored records, newest first.
func (a *App) Failures() ([]failures.Summary, *Error) {
	l, err := a.fails.List()
	if err != nil {
		return nil, errf(500, "", "%v", err)
	}
	return l, nil
}

func failureErr(id string, err error) *Error {
	if errors.Is(err, failures.ErrNotFound) {
		return errf(404, KindNotFound, "no failure record %q", id)
	}
	return errf(500, "", "%v", err)
}

// FailureRaw returns the stored record file.
func (a *App) FailureRaw(id string) ([]byte, *Error) {
	b, err := a.fails.Raw(id)
	if err != nil {
		return nil, failureErr(id, err)
	}
	return b, nil
}

// DeleteFailure removes a record.
func (a *App) DeleteFailure(id string) *Error {
	if err := a.fails.Delete(id); err != nil {
		return failureErr(id, err)
	}
	return nil
}

// ReplayCommand is the PowerShell command that replays a record through the proxy.
func (a *App) ReplayCommand(id string) (string, *Error) {
	if _, err := a.fails.Raw(id); err != nil {
		return "", failureErr(id, err)
	}
	exe := a.opt.Exe
	if exe == "" {
		var err error
		if exe, err = os.Executable(); err != nil {
			exe = "infer-hub.exe"
		}
	}
	return failures.ReplayCommand(exe, a.fails.Path(id), failures.DefaultReplayCount,
		ProxyURL(a.Settings().ProxyPort)), nil
}
