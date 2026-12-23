// Package app wires config, supervisor and proxy together. The UI server and the console talk
// only to App. Events from all parts go to an in-process bus (SSE) and to Options.OnEvent.
package app

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"infer-hub/internal/autostart"
	"infer-hub/internal/config"
	"infer-hub/internal/engine"
	"infer-hub/internal/failures"
	"infer-hub/internal/gpu"
	"infer-hub/internal/launch"
	"infer-hub/internal/llamacpp"
	"infer-hub/internal/logparse"
	"infer-hub/internal/memopts"
	"infer-hub/internal/picker"
	"infer-hub/internal/ports"
	"infer-hub/internal/proxy"
	"infer-hub/internal/pyenv"
	"infer-hub/internal/supervisor"
	"infer-hub/internal/sysmem"
	"infer-hub/internal/tuner"
	"infer-hub/internal/usage"
	"infer-hub/internal/winproc"
)

// Event sources.
const (
	SrcServer = "server"
	SrcProxy  = "proxy"
	SrcApp    = "app"
)

// App event types (source "app" unless noted).
const (
	EvStartFailed    = "start-failed"  // source server; Data *supervisor.Error
	EvProxyListen    = "listening"     // source proxy; Data {port, url}
	EvProxyListenErr = "listen-error"  // source proxy; Data {port, message}
	EvSettings       = "settings"      // Data Settings
	EvProfiles       = "profiles"      // profiles changed; Data {ids}
	EvModels         = "models"        // rescan; Data RescanResult
	EvFailureSaved   = "failure-saved" // Data failures.Summary
	EvFailureError   = "failure-error" // a record could not be saved; Data {message}
	EvCleanup        = "cleanup"       // Init removed stale launch / probe files; Data {message}
)

// Event is one bus message. Data is the source-specific payload.
type Event struct {
	Source string    `json:"source"`
	Type   string    `json:"type"`
	At     time.Time `json:"at"`
	Data   any       `json:"data,omitempty"`
}

// Error is an API-level failure with an HTTP status.
type Error struct {
	Status   int          `json:"-"`
	Kind     string       `json:"kind,omitempty"`
	Message  string       `json:"error"`
	Problems []string     `json:"problems,omitempty"`
	Owner    *ports.Owner `json:"owner,omitempty"`
}

func (e *Error) Error() string { return e.Message }

func errf(status int, kind, format string, a ...any) *Error {
	return &Error{Status: status, Kind: kind, Message: fmt.Sprintf(format, a...)}
}

// Error kinds of App itself (supervisor kinds pass through).
const (
	KindSetup    = "setup"     // ninfer-serve path or models dir not valid yet
	KindInvalid  = "invalid"   // bad input
	KindNotFound = "not-found" // unknown profile
	KindExists   = "exists"    // profile id taken
	KindConflict = "conflict"  // not possible in the current state
	KindNoModel  = "no-model"  // profile's model file missing
)

// Options configure New.
type Options struct {
	Store     *config.Store
	Version   string
	ServeEnv  []string    // environment for ninfer-serve (nil = inherit); tests use the fake server
	OnEvent   func(Event) // synchronous; must not call back into App
	KillGrace time.Duration
	// FailureDelay is how long a tool failure waits for the server's WARN line before the
	// record is written (default 1.5 s; Shutdown cuts it short).
	FailureDelay time.Duration
	Exe          string // this program, for replay commands (default os.Executable)
	// GPUs lists the GPUs for the tuner and /api/gpu (default nvidia-smi).
	GPUs func(ctx context.Context) ([]gpu.GPU, error)
	// VRAMInterval is the VRAM sampling period while a server runs (default 2 s).
	VRAMInterval time.Duration
	// HostMem reads host RAM for the Memory samples (default sysmem.Host).
	HostMem func() (sysmem.HostMem, error)
	// TreeMem reads the working set (MiB) of a process and its descendants (default
	// sysmem.TreeWorkingSet).
	TreeMem func(pid int) (int64, error)
	// UsageInterval is the longest a counted request waits before usage.json is written
	// (default usage.DefaultInterval).
	UsageInterval time.Duration
	// Pick shows the native folder / file dialog (default picker.Pick).
	Pick func(ctx context.Context, r picker.Request) (string, error)
	// Autostart is the "Start with Windows" Run value (nil: not available, tests).
	Autostart autostart.Store
	// AutostartCommand is what the Run value is set to: this program and its config dir.
	AutostartCommand string
}

// PathCheck is the validation result of one configured path.
type PathCheck struct {
	OK      bool   `json:"ok"`
	Error   string `json:"error,omitempty"`
	Version string `json:"version,omitempty"` // ninferServe: what --version printed
	Models  int    `json:"models"`            // modelsDir: number of *.ninfer files
	Python  string `json:"python,omitempty"`  // basalt: the Python passed as --python ("" = none)
	// basalt (§3.5): where Python comes from (config.PySource*), its version, and whether a
	// runner environment is made (false: it will be made at the first start).
	PythonSource  string `json:"pythonSource,omitempty"`
	PythonVersion string `json:"pythonVersion,omitempty"`
	PythonReady   bool   `json:"pythonReady,omitempty"`
	// runner environment: the requirements file it is made from and how (config.PyMethod*)
	PythonRequirements string `json:"pythonRequirements,omitempty"`
	PythonMethod       string `json:"pythonMethod,omitempty"`
}

// Setup tells whether both paths are valid (the rest of the UI is disabled until then). Basalt
// is optional (§3.4) and does not count for Ready.
type Setup struct {
	Ready       bool      `json:"ready"`
	NinferServe PathCheck `json:"ninferServe"`
	ModelsDir   PathCheck `json:"modelsDir"`
	Basalt      PathCheck `json:"basalt"`
	Llama       PathCheck `json:"llama"`
}

// App is the running application.
type App struct {
	opt   Options
	store *config.Store
	sup   *supervisor.Supervisor
	proxy *proxy.Proxy
	fails *failures.Store
	bus   bus

	metrics metrics // request / VRAM history for the UI charts

	usage        *usage.Store // token counters per profile (§3.2)
	usageOpenErr error        // reported by Init

	warnMu   sync.Mutex
	warnings []failures.Warning // recent "tool markup returned as text" server lines
	pending  sync.WaitGroup     // failure records being written
	flushNow chan struct{}      // closed by Shutdown

	opMu sync.Mutex // serializes settings changes and start/stop/restart

	mu         sync.Mutex
	settings   config.Settings
	setup      Setup
	newModels  []string
	proxySrv   *http.Server
	proxyErr   string
	accept     chan struct{} // closed when the supervisor enters "starting"
	closed     bool
	tuner      *tunerRun     // current or last parameter-assistant run
	runUsage   *RunUsage     // token counters of the current or last server run
	energyPend energyPending // run energy not yet in the usage store (Stage 38)

	pyMaker *pyenv.Maker // Basalt's Python environments (§3.5)
	prepare *prepareRun  // current or last Settings "Prepare Python" run

	picking atomic.Bool // a PickPath dialog is open
}

// New loads the settings and creates the supervisor and proxy (nothing is started).
func New(o Options) (*App, error) {
	st, err := o.Store.Settings()
	if err != nil {
		return nil, err
	}
	if o.FailureDelay <= 0 {
		o.FailureDelay = 1500 * time.Millisecond
	}
	a := &App{opt: o, store: o.Store, settings: st, flushNow: make(chan struct{}),
		fails: failures.NewStore(o.Store.FailuresDir(), st.FailuresKeep)}
	a.bus.subs = map[chan Event]struct{}{}
	a.pyMaker = &pyenv.Maker{}
	o.Store.SetModelKinds(engine.ModelKinds())
	a.openUsage()
	a.sup = supervisor.New(supervisor.Options{ServeExe: st.NinferServe, Env: o.ServeEnv,
		OnEvent: a.onServerEvent, KillGrace: o.KillGrace})
	a.proxy, err = proxy.New(proxy.Options{Upstream: upstreamURL(st.ServerPort),
		Strict: proxy.Strict{Enabled: true}, OnEvent: a.onProxyEvent})
	if err != nil {
		return nil, err
	}
	return a, nil
}

func upstreamURL(port int) string { return "http://" + ports.Host + ":" + strconv.Itoa(port) }

// ProxyURL is the base URL clients use.
func ProxyURL(port int) string { return upstreamURL(port) + "/v1" }

// Init validates the paths, creates default profiles for new models and starts the proxy
// (when autostartProxy). Problems are reported in Status, not returned.
func (a *App) Init(ctx context.Context) {
	a.opMu.Lock()
	defer a.opMu.Unlock()
	if a.usageOpenErr != nil {
		a.usageError(a.usageOpenErr) // counting starts from empty; the old file is kept (usage.Open)
		a.usageOpenErr = nil
	}
	a.cleanup()
	st := a.Settings()
	setup := a.checkAll(ctx, st)
	a.mu.Lock()
	a.setup = setup
	a.mu.Unlock()
	if setup.ModelsDir.OK {
		a.rescan()
	}
	if st.AutostartProxy {
		a.mu.Lock()
		a.startProxyLocked()
		a.mu.Unlock()
	}
}

// cleanup removes launch files no profile uses and probe folders a crashed tuner left (§3,
// §4). Init runs it before anything can start a server or the tuner.
func (a *App) cleanup() {
	var msgs []string
	if ps, err := a.store.Profiles(); err != nil {
		msgs = append(msgs, "launch folder not cleaned: "+err.Error())
	} else {
		removed, failed, err := a.store.SweepLaunch(engine.KeepLaunchFiles(ps))
		switch {
		case err != nil:
			msgs = append(msgs, "launch folder not cleaned: "+err.Error())
		case len(removed) > 0:
			msgs = append(msgs, fmt.Sprintf("launch folder: removed %d unused file(s)", len(removed)))
		}
		if len(failed) > 0 {
			msgs = append(msgs, "launch folder: cannot remove "+strings.Join(failed, ", "))
		}
	}
	if failed := tuner.RemoveLeftovers(a.store.TunerTempBase()); len(failed) > 0 {
		msgs = append(msgs, "cannot remove old tuner folders: "+strings.Join(failed, ", "))
	}
	for _, m := range msgs {
		a.emit(SrcApp, EvCleanup, map[string]any{"message": m})
	}
}

func (a *App) emit(src, typ string, data any) {
	e := Event{Source: src, Type: typ, At: time.Now(), Data: data}
	a.bus.publish(e)
	if a.opt.OnEvent != nil {
		func() {
			defer func() { recover() }()
			a.opt.OnEvent(e)
		}()
	}
}

// Subscribe returns a channel of events (buffered; events are dropped for a slow reader) and
// a cancel func. The channel is closed on cancel or Shutdown.
func (a *App) Subscribe() (<-chan Event, func()) { return a.bus.subscribe(1024) }

// server-event kinds forwarded to subscribers; the rest stay internal (the raw line is sent anyway).
var forwardKinds = map[logparse.Kind]bool{
	logparse.KindReady: true, logparse.KindCapacity: true, logparse.KindRequestDone: true,
	logparse.KindToolMarkup: true, logparse.KindOOM: true, logparse.KindError: true,
	logparse.KindMonitorWarn: true,
}

func (a *App) onServerEvent(e supervisor.Event) {
	a.onMetricsServerEvent(e)
	a.onUsageServerEvent(e)
	if e.Type == supervisor.EvState && e.State == supervisor.Starting {
		a.mu.Lock()
		if a.accept != nil {
			close(a.accept)
			a.accept = nil
		}
		a.mu.Unlock()
	}
	if e.Type == supervisor.EvServer && e.Server != nil && e.Server.Kind == logparse.KindToolMarkup {
		a.addWarning(e)
	}
	if e.Type == supervisor.EvServer && (e.Server == nil || !forwardKinds[e.Server.Kind]) {
		return
	}
	a.emit(SrcServer, e.Type, e)
}

// ToolFailure is the bus payload of a proxy tool-failure (bodies stay out of the event stream).
type ToolFailure struct {
	ID          uint64 `json:"id"`
	Stream      bool   `json:"stream"`
	Status      int    `json:"status"`
	Snippet     string `json:"snippet"`
	StrictRetry bool   `json:"strictRetry"`
	Replay      bool   `json:"replay"`
}

func (a *App) onProxyEvent(e proxy.Event) {
	if e.Type == proxy.EventToolCalls {
		a.sup.AddProxyToolCalls(e.ToolCalls)
	}
	if e.Type == proxy.EventToolFailure && e.Failure != nil {
		f := e.Failure
		a.emit(SrcProxy, e.Type, ToolFailure{ID: e.ID, Stream: e.Stream, Status: f.Status, Snippet: f.Snippet,
			StrictRetry: f.StrictRetry, Replay: f.Replay})
		if !f.Replay { // replays are counted, not stored again
			a.saveFailureLater(e.ID, f)
		}
		return
	}
	a.emit(SrcProxy, e.Type, e)
}

// Settings returns the current settings.
func (a *App) Settings() config.Settings {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.settings
}

// SetupState returns the last path validation.
func (a *App) SetupState() Setup {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.setup
}

func (a *App) checkAll(ctx context.Context, st config.Settings) Setup {
	s := Setup{NinferServe: checkServe(ctx, st.NinferServe, a.opt.ServeEnv), ModelsDir: checkModelsDir(st.ModelsDir),
		Basalt: checkBasalt(ctx, st, a.opt.ServeEnv), Llama: checkLlama(ctx, st.LlamaServerExe, a.opt.ServeEnv)}
	a.basaltPyCheck(ctx, st, &s.Basalt)
	s.Ready = s.NinferServe.OK && s.ModelsDir.OK
	return s
}

// checkServe runs `exe --version` (cwd = its directory); the output must start with "ninfer-serve".
func checkServe(ctx context.Context, exe string, env []string) PathCheck {
	if exe == "" {
		return PathCheck{Error: "not set"}
	}
	if !filepath.IsAbs(exe) {
		return PathCheck{Error: "must be an absolute path"}
	}
	info, err := os.Stat(exe)
	if err != nil {
		return PathCheck{Error: "not found: " + exe}
	}
	if !info.Mode().IsRegular() {
		return PathCheck{Error: "not a file: " + exe}
	}
	ctx, cancel := context.WithTimeout(ctx, 15*time.Second)
	defer cancel()
	cmd := winproc.HideWindow(exec.CommandContext(ctx, exe, "--version"))
	cmd.Dir = filepath.Dir(exe)
	cmd.Env = env
	out, err := cmd.CombinedOutput()
	first, _, _ := strings.Cut(strings.TrimSpace(string(out)), "\n")
	first = strings.TrimSpace(first)
	if err != nil {
		msg := fmt.Sprintf("`%s --version` failed: %v", filepath.Base(exe), err)
		if first != "" {
			msg += ": " + first
		}
		return PathCheck{Error: msg}
	}
	if !strings.HasPrefix(first, "ninfer-serve") {
		return PathCheck{Error: fmt.Sprintf("`%s --version` does not look like ninfer-serve: %q", filepath.Base(exe), first)}
	}
	return PathCheck{OK: true, Version: strings.TrimSpace(strings.TrimPrefix(first, "ninfer-serve"))}
}

// checkBasalt checks basaltExe (a file named basalt.exe) and the Python it will get: a set
// basaltPython must be a file; unset, the install's default is used when it exists (§3.4).
// The version is what `basalt.exe --version` prints (cwd = the Basalt top directory); a probe
// that fails leaves it empty and does not fail the check.
func checkBasalt(ctx context.Context, st config.Settings, env []string) PathCheck {
	exe := st.BasaltExe
	if exe == "" {
		return PathCheck{Error: "not set"}
	}
	if !filepath.IsAbs(exe) {
		return PathCheck{Error: "must be an absolute path"}
	}
	if !strings.EqualFold(filepath.Base(exe), config.BasaltExeName) {
		return PathCheck{Error: "must name " + config.BasaltExeName}
	}
	info, err := os.Stat(exe)
	if err != nil {
		return PathCheck{Error: "not found: " + exe}
	}
	if !info.Mode().IsRegular() {
		return PathCheck{Error: "not a file: " + exe}
	}
	if py := st.BasaltPython; py != "" {
		if !filepath.IsAbs(py) {
			return PathCheck{Error: "basaltPython must be an absolute path"}
		}
		if info, err := os.Stat(py); err != nil || !info.Mode().IsRegular() {
			return PathCheck{Error: "basaltPython not found: " + py}
		}
	}
	return PathCheck{OK: true, Python: st.BasaltPythonPath(), Version: basaltVersion(ctx, exe, env)}
}

// basaltVersion runs `basalt.exe --version` and returns its first line ("" on failure).
func basaltVersion(ctx context.Context, exe string, env []string) string {
	ctx, cancel := context.WithTimeout(ctx, 15*time.Second)
	defer cancel()
	cmd := winproc.HideWindow(exec.CommandContext(ctx, exe, "--version"))
	cmd.Dir = filepath.Dir(filepath.Dir(exe))
	cmd.Env = env
	out, err := cmd.Output()
	if err != nil {
		return ""
	}
	first, _, _ := strings.Cut(strings.TrimSpace(string(out)), "\n")
	first = strings.TrimSpace(strings.TrimPrefix(strings.TrimSpace(first), "basalt"))
	if len(first) > 64 {
		return ""
	}
	return first
}

// checkLlama checks llamaServerExe (a file named llama-server.exe, §3.8). The version is the
// `version:` line of `llama-server.exe --version` (stderr, cwd = its folder); a probe that fails
// leaves it empty and does not fail the check.
func checkLlama(ctx context.Context, exe string, env []string) PathCheck {
	if exe == "" {
		return PathCheck{Error: "not set"}
	}
	if !filepath.IsAbs(exe) {
		return PathCheck{Error: "must be an absolute path"}
	}
	if !strings.EqualFold(filepath.Base(exe), config.LlamaServerExeName) {
		return PathCheck{Error: "must name " + config.LlamaServerExeName}
	}
	info, err := os.Stat(exe)
	if err != nil {
		return PathCheck{Error: "not found: " + exe}
	}
	if !info.Mode().IsRegular() {
		return PathCheck{Error: "not a file: " + exe}
	}
	return PathCheck{OK: true, Version: llamaVersion(ctx, exe, env)}
}

// llamaVersion runs `llama-server.exe --version` and returns its version line without the
// `version:` prefix ("1.2.0-dev (build 13516, commit 8f3abefc7)"; "" on failure).
func llamaVersion(ctx context.Context, exe string, env []string) string {
	ctx, cancel := context.WithTimeout(ctx, 15*time.Second)
	defer cancel()
	cmd := winproc.HideWindow(exec.CommandContext(ctx, exe, "--version"))
	cmd.Dir = filepath.Dir(exe)
	cmd.Env = env
	out, err := cmd.CombinedOutput()
	if err != nil {
		return ""
	}
	for _, l := range strings.Split(string(out), "\n") {
		if v, ok := strings.CutPrefix(strings.TrimSpace(l), "version:"); ok {
			if v = strings.TrimSpace(v); len(v) <= 80 {
				return v
			}
		}
	}
	return ""
}

func checkModelsDir(dir string) PathCheck {
	if dir == "" {
		return PathCheck{Error: "not set"}
	}
	if !filepath.IsAbs(dir) {
		return PathCheck{Error: "must be an absolute path"}
	}
	info, err := os.Stat(dir)
	if err != nil {
		return PathCheck{Error: "not found: " + dir}
	}
	if !info.IsDir() {
		return PathCheck{Error: "not a directory: " + dir}
	}
	ms, _, err := config.ScanKinds(dir, engine.ModelKinds())
	if err != nil {
		return PathCheck{Error: err.Error()}
	}
	return PathCheck{OK: true, Models: len(ms)}
}

// cleanPath trims spaces and the quotes Explorer's "Copy as path" adds.
func cleanPath(s string) string {
	s = strings.TrimSpace(s)
	if len(s) >= 2 && s[0] == '"' && s[len(s)-1] == '"' {
		s = strings.TrimSpace(s[1 : len(s)-1])
	}
	if s == "" {
		return ""
	}
	return filepath.Clean(s)
}

func (a *App) serverBusy() bool {
	switch a.sup.State() {
	case supervisor.Starting, supervisor.Ready, supervisor.Stopping:
		return true
	}
	return false
}

// SettingsResult is returned by UpdateSettings.
type SettingsResult struct {
	Settings config.Settings `json:"settings"`
	Setup    Setup           `json:"setup"`
	Created  []string        `json:"created,omitempty"` // default profiles made for new models
	// The Run value (§5 Startup); not in settings.json.
	StartWithWindows        bool   `json:"startWithWindows"`
	StartWithWindowsCommand string `json:"startWithWindowsCommand"`
	StartWithWindowsOther   bool   `json:"startWithWindowsOther"` // it starts another exe
}

// UpdateSettings applies a JSON patch (a subset of settings.json fields). A changed path must
// be valid; ports, the ninfer-serve path and the models dir cannot change while a server runs.
// normalizePaths cleans the path settings (quotes from "Copy as path" removed) and turns a
// directory given for an exe into the exe inside it.
func normalizePaths(s *config.Settings) {
	s.NinferServe, s.ModelsDir = cleanPath(s.NinferServe), cleanPath(s.ModelsDir)
	s.BasaltExe, s.BasaltPython = cleanPath(s.BasaltExe), cleanPath(s.BasaltPython)
	if s.NinferServe != "" && filepath.IsAbs(s.NinferServe) {
		if info, err := os.Stat(s.NinferServe); err == nil && info.IsDir() {
			s.NinferServe = filepath.Join(s.NinferServe, "ninfer-serve.exe")
		}
	}
	if s.BasaltExe != "" && filepath.IsAbs(s.BasaltExe) {
		if info, err := os.Stat(s.BasaltExe); err == nil && info.IsDir() {
			s.BasaltExe = filepath.Join(s.BasaltExe, config.BasaltExeName)
		}
	}
	s.LlamaServerExe = cleanPath(s.LlamaServerExe)
	if s.LlamaServerExe != "" && filepath.IsAbs(s.LlamaServerExe) {
		if info, err := os.Stat(s.LlamaServerExe); err == nil && info.IsDir() {
			s.LlamaServerExe = filepath.Join(s.LlamaServerExe, config.LlamaServerExeName)
		}
	}
}

// CheckSettings validates the paths of the current settings with a patch applied, without
// saving anything (the Settings form checks while typing).
func (a *App) CheckSettings(ctx context.Context, patch []byte) (*SettingsResult, *Error) {
	patch, _, e := splitStartWithWindows(patch)
	if e != nil {
		return nil, e
	}
	next := a.Settings()
	dec := json.NewDecoder(bytes.NewReader(patch))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&next); err != nil {
		return nil, errf(400, KindInvalid, "invalid settings: %v", err)
	}
	normalizePaths(&next)
	return &SettingsResult{Settings: next, Setup: a.checkAll(ctx, next)}, nil
}

func (a *App) UpdateSettings(ctx context.Context, patch []byte) (*SettingsResult, *Error) {
	a.opMu.Lock()
	defer a.opMu.Unlock()
	patch, wantStart, e := splitStartWithWindows(patch)
	if e != nil {
		return nil, e
	}
	cur := a.Settings()
	next := cur
	dec := json.NewDecoder(bytes.NewReader(patch))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&next); err != nil {
		return nil, errf(400, KindInvalid, "invalid settings: %v", err)
	}
	next.Schema = config.Schema
	normalizePaths(&next)
	if err := next.Validate(); err != nil {
		return nil, errf(400, KindInvalid, "%v", err)
	}
	if a.serverBusy() && (next.ServerPort != cur.ServerPort || next.NinferServe != cur.NinferServe ||
		next.ModelsDir != cur.ModelsDir || next.BasaltExe != cur.BasaltExe || next.BasaltPython != cur.BasaltPython ||
		next.LlamaServerExe != cur.LlamaServerExe) {
		return nil, errf(409, KindConflict, "stop the server before changing serverPort, ninferServe, modelsDir, basaltExe, basaltPython or llamaServerExe")
	}
	setup := a.checkAll(ctx, next)
	if next.NinferServe != cur.NinferServe && next.NinferServe != "" && !setup.NinferServe.OK {
		return nil, errf(400, KindInvalid, "ninferServe: %s", setup.NinferServe.Error)
	}
	if next.ModelsDir != cur.ModelsDir && next.ModelsDir != "" && !setup.ModelsDir.OK {
		return nil, errf(400, KindInvalid, "modelsDir: %s", setup.ModelsDir.Error)
	}
	if (next.BasaltExe != cur.BasaltExe || next.BasaltPython != cur.BasaltPython) && next.BasaltExe != "" && !setup.Basalt.OK {
		return nil, errf(400, KindInvalid, "basaltExe: %s", setup.Basalt.Error)
	}
	if next.LlamaServerExe != cur.LlamaServerExe && next.LlamaServerExe != "" && !setup.Llama.OK {
		return nil, errf(400, KindInvalid, "llamaServerExe: %s", setup.Llama.Error)
	}
	undoStart := func() {}
	if wantStart != nil {
		if undoStart, e = a.applyStartWithWindows(*wantStart); e != nil {
			return nil, e
		}
	}
	if err := a.store.SaveSettings(next); err != nil {
		undoStart()
		return nil, errf(500, "", "cannot save settings: %v", err)
	}
	a.sup.SetServeExe(next.NinferServe)
	a.proxy.SetUpstream(upstreamURL(next.ServerPort))
	a.mu.Lock()
	a.settings, a.setup = next, setup
	a.fails.SetKeep(next.FailuresKeep)
	switch { // autostartProxy is the proxy's on/off switch (§5)
	case !next.AutostartProxy:
		a.stopProxyLocked()
		a.proxyErr = ""
	case next.ProxyPort != cur.ProxyPort:
		a.stopProxyLocked()
		a.startProxyLocked()
	case a.proxySrv == nil:
		a.startProxyLocked()
	}
	a.mu.Unlock()
	res := &SettingsResult{Settings: next, Setup: setup}
	if setup.ModelsDir.OK { // cheap; picks up models added since the last scan
		if r, err := a.rescan(); err == nil {
			res.Created = r.Created
		}
	}
	a.fillStartWithWindows(res)
	a.emit(SrcApp, EvSettings, res)
	return res, nil
}

// ModelView is a model file with the profiles that use it, its engine ("ninfer", "basalt") and
// family (§3.1; Basalt: the architecture id, §3.4; "" when unknown).
type ModelView struct {
	config.Model
	Engine   string   `json:"engine"`
	Family   string   `json:"family"`
	MoE      *bool    `json:"moe,omitempty"` // Stage 39: absent = unknown
	Profiles []string `json:"profiles"`
}

// TableView is an n-gram table file with the model files it matches (§3.3).
type TableView struct {
	config.Model
	Models []string `json:"models"`
}

// ModelsResult lists the models and the n-gram tables of the models dir.
type ModelsResult struct {
	Models []ModelView `json:"models"`
	Tables []TableView `json:"tables"`
}

// RescanResult lists the models, the tables and the default profiles created for new models.
type RescanResult struct {
	ModelsResult
	Created []string `json:"created"`
}

func (a *App) requireSetup() *Error {
	if !a.SetupState().Ready {
		return errf(409, KindSetup, "set the path to ninfer-serve.exe and the models directory first")
	}
	return nil
}

// Rescan scans the models dir and creates default profiles for models no profile uses.
func (a *App) Rescan() (*RescanResult, *Error) {
	if e := a.requireSetup(); e != nil {
		return nil, e
	}
	r, err := a.rescan()
	if err != nil {
		return nil, errf(500, "", "%v", err)
	}
	return r, nil
}

func (a *App) rescan() (*RescanResult, error) {
	dir := a.Settings().ModelsDir
	_, created, err := a.store.EnsureDefaultProfiles(dir)
	if err != nil {
		return nil, err
	}
	ms, err := a.models(dir)
	if err != nil {
		return nil, err
	}
	a.mu.Lock()
	a.setup.ModelsDir.Models = len(ms.Models)
	for _, id := range created {
		if !contains(a.newModels, id) {
			a.newModels = append(a.newModels, id)
		}
	}
	a.mu.Unlock()
	r := &RescanResult{ModelsResult: *ms, Created: created}
	a.emit(SrcApp, EvModels, r)
	return r, nil
}

func contains(list []string, s string) bool {
	for _, x := range list {
		if x == s {
			return true
		}
	}
	return false
}

// Models lists the model files in the models dir with the profiles that use each, and the
// n-gram tables with the models each one matches.
func (a *App) Models() (*ModelsResult, *Error) {
	if e := a.requireSetup(); e != nil {
		return nil, e
	}
	ms, err := a.models(a.Settings().ModelsDir)
	if err != nil {
		return nil, errf(500, "", "%v", err)
	}
	return ms, nil
}

func (a *App) models(dir string) (*ModelsResult, error) {
	ms, ts, err := config.ScanKinds(dir, engine.ModelKinds())
	if err != nil {
		return nil, err
	}
	ps, err := a.store.Profiles()
	if err != nil {
		return nil, err
	}
	out := &ModelsResult{Models: make([]ModelView, 0, len(ms)), Tables: make([]TableView, 0, len(ts))}
	for _, m := range ms {
		eng := engine.ForModel(m.File)
		path := filepath.Join(dir, m.File)
		out.Models = append(out.Models, ModelView{Model: m, Engine: eng.Name(), Family: eng.Family(path), MoE: eng.MoE(path),
			Profiles: config.ProfilesForModel(ps, dir, m.File)})
	}
	for _, t := range ts {
		out.Tables = append(out.Tables, TableView{Model: t, Models: []string{}})
	}
	for _, m := range ms {
		for _, f := range config.MatchingTables(dir, filepath.Join(dir, m.File), ts) {
			for i := range out.Tables {
				if out.Tables[i].File == f {
					out.Tables[i].Models = append(out.Tables[i].Models, m.File)
				}
			}
		}
	}
	return out, nil
}

// ProfileView is a profile plus whether its model file exists.
type ProfileView struct {
	config.Profile
	Engine      string `json:"engine"` // from the model's extension (§3.4)
	ModelExists bool   `json:"modelExists"`
	New         bool   `json:"new,omitempty"` // default profile created for a model found in this session
	// MoE of the profile's current model file (Stage 39.6; absent = unknown or no file).
	MoE *bool `json:"moe,omitempty"`
	// Tune is what the parameter assistant offers for the profile (Stage 41; absent = no file).
	Tune *engine.TuneInfo `json:"tune,omitempty"`
	// Warnings are the option checks that did not stop a save (§3.6); only in its response.
	Warnings []string `json:"warnings,omitempty"`
}

// profileView is the view of p for the models dir dir.
func profileView(p config.Profile, dir string) ProfileView {
	eng := engine.ForProfile(&p)
	v := ProfileView{Profile: p, Engine: eng.Name(), ModelExists: dir != "" && p.ModelExists(dir)}
	if v.ModelExists {
		v.MoE = eng.MoE(p.ModelPath(dir))
		t := eng.TuneInfo(&p, dir)
		v.Tune = &t
	}
	return v
}

// Profiles lists all profiles.
func (a *App) Profiles() ([]ProfileView, *Error) {
	ps, err := a.store.Profiles()
	if err != nil {
		return nil, errf(500, "", "%v", err)
	}
	dir := a.Settings().ModelsDir
	a.mu.Lock()
	news := append([]string(nil), a.newModels...)
	a.mu.Unlock()
	out := make([]ProfileView, 0, len(ps))
	for _, p := range ps {
		v := profileView(p, dir)
		v.New = contains(news, p.ID)
		out = append(out, v)
	}
	return out, nil
}

// Profile returns one profile.
func (a *App) Profile(id string) (*ProfileView, *Error) {
	p, err := a.store.Profile(id)
	if errors.Is(err, config.ErrNotFound) {
		return nil, errf(404, KindNotFound, "no profile %q", id)
	} else if err != nil {
		return nil, errf(500, "", "%v", err)
	}
	dir := a.Settings().ModelsDir
	v := profileView(p, dir)
	return &v, nil
}

func validationError(err error) *Error {
	e := &Error{Status: 400, Kind: KindInvalid, Message: err.Error()}
	var le *launch.Error
	if errors.As(err, &le) {
		e.Problems = le.Problems
	}
	return e
}

// CreateProfile adds a new profile (409 when the id exists).
func (a *App) CreateProfile(p config.Profile) (*ProfileView, *Error) {
	if _, err := a.store.Profile(p.ID); err == nil {
		return nil, errf(409, KindExists, "profile %q already exists", p.ID)
	}
	p.Favorite = false // a new profile (incl. a duplicate or tuner result) is never a favorite
	return a.putProfile(p)
}

// PutProfile inserts or replaces the profile with this id.
func (a *App) PutProfile(id string, p config.Profile) (*ProfileView, *Error) {
	if p.ID == "" {
		p.ID = id
	}
	if p.ID != id {
		return nil, errf(400, KindInvalid, "profile id in the body (%q) does not match the URL (%q)", p.ID, id)
	}
	// favorite is changed only by SetFavorite: keep the stored value
	old, err := a.store.Profile(id)
	p.Favorite = err == nil && old.Favorite
	return a.putProfile(p)
}

// SetFavorite marks or unmarks a profile as favorite without touching its other fields.
func (a *App) SetFavorite(id string, fav bool) (*ProfileView, *Error) {
	if _, err := a.store.SetFavorite(id, fav); errors.Is(err, config.ErrNotFound) {
		return nil, errf(404, KindNotFound, "no profile %q", id)
	} else if err != nil {
		return nil, errf(500, "", "%v", err)
	}
	a.emit(SrcApp, EvProfiles, map[string]any{"ids": []string{id}})
	return a.Profile(id)
}

func (a *App) putProfile(p config.Profile) (*ProfileView, *Error) {
	if p.Options == nil {
		p.Options = map[string]any{}
	}
	if p.StrictTools.Only == nil {
		p.StrictTools.Only = []string{}
	}
	if p.Name == "" {
		p.Name = p.ID
	}
	eng := engine.ForProfile(&p)
	p.Options = eng.NormalizeOptions(p.Options) // stored under the names the runner reads (§3.8)
	if err := eng.Validate(&p); err != nil {
		return nil, validationError(err)
	}
	if err := a.store.PutProfile(p); err != nil {
		return nil, validationError(err)
	}
	a.forgetNew(p.ID) // a saved profile has been reviewed: no longer "new"
	a.emit(SrcApp, EvProfiles, map[string]any{"ids": []string{p.ID}})
	v, e := a.Profile(p.ID)
	if e == nil {
		v.Warnings = eng.Warnings(&p, a.Settings().ModelsDir)
	}
	return v, e
}

// forgetNew drops id from the default profiles created for new models in this session.
func (a *App) forgetNew(id string) {
	a.mu.Lock()
	defer a.mu.Unlock()
	for i, x := range a.newModels {
		if x == id {
			a.newModels = append(a.newModels[:i], a.newModels[i+1:]...)
			return
		}
	}
}

// DeleteProfile removes a profile (not the one the server is running).
func (a *App) DeleteProfile(id string) *Error {
	a.opMu.Lock() // a start of id cannot slip in between the in-use check and the delete
	defer a.opMu.Unlock()
	if a.serverBusy() {
		if r := a.sup.Status().Run; r != nil && r.ProfileID == id {
			return errf(409, KindConflict, "profile %q is in use by the running server", id)
		}
	}
	if err := a.store.DeleteProfile(id); errors.Is(err, config.ErrNotFound) {
		return errf(404, KindNotFound, "no profile %q", id)
	} else if err != nil {
		return errf(500, "", "%v", err)
	}
	a.forgetNew(id)
	a.dropPendingEnergy(id)
	if err := a.usage.Delete(id); err != nil {
		a.usageError(err)
	}
	a.emit(SrcApp, EvProfiles, map[string]any{"ids": []string{id}, "deleted": true})
	a.emit(SrcApp, EvUsage, a.Usage())
	return nil
}

// OptionsCatalog is the memory / context catalog (§3.1) for a model file's family.
type OptionsCatalog struct {
	Model  string `json:"model"`
	Engine string `json:"engine"`
	Family string `json:"family"`
	// MoE: the model's kind (Stage 39), absent when unknown; Entries hold only what it can use.
	MoE     *bool           `json:"moe,omitempty"`
	Entries []memopts.Entry `json:"entries"`
	// Sampling: the model file's own sampling values by option name (§3.7), for the editor.
	Sampling map[string]float64 `json:"sampling,omitempty"`
	// Sidecars: llama.cpp's vision projectors and drafters in the model's folder (§3.8), for the
	// mmproj and model-draft pickers; nil for other engines.
	Sidecars *llamacpp.SidecarSet `json:"sidecars,omitempty"`
}

// Catalog returns the catalog entries that apply to a model (model may be empty: common entries).
// The family comes from the model file in the models directory (§3.1, Stage 19).
func (a *App) Catalog(model string) OptionsCatalog {
	eng := engine.ForModel(model)
	if model == "" {
		return OptionsCatalog{Engine: eng.Name(), Entries: eng.Catalog(memopts.FamilyNone)}
	}
	p := config.Profile{Model: model}
	path := p.ModelPath(a.Settings().ModelsDir)
	c := OptionsCatalog{Model: model, Engine: eng.Name(), Family: eng.Family(path), MoE: eng.MoE(path),
		Entries: engine.ModelCatalog(eng, path), Sampling: eng.Sampling(path)}
	if eng == engine.Llama {
		sc := llamacpp.Sidecars(a.Settings().ModelsDir, model)
		c.Sidecars = &sc
	}
	return c
}

// Preview is the launch file and command line a profile would produce.
type Preview struct {
	OK          bool     `json:"ok"`
	Ini         string   `json:"ini,omitempty"`
	IniPath     string   `json:"iniPath,omitempty"`
	Argv        []string `json:"argv,omitempty"`
	CommandLine string   `json:"commandLine,omitempty"`
	Errors      []string `json:"errors,omitempty"`
	Warnings    []string `json:"warnings,omitempty"` // option checks that do not stop a start (§3.6)
}

// Preview renders a (possibly unsaved) profile.
func (a *App) Preview(p config.Profile) Preview {
	st := a.Settings()
	eng := engine.ForProfile(&p)
	warnings := eng.Warnings(&p, st.ModelsDir)
	l, err := eng.Build(launch.Input{Profile: &p, ModelsDir: st.ModelsDir, Version: a.opt.Version, Now: time.Now(), Port: st.ServerPort})
	if err != nil {
		var le *launch.Error
		if errors.As(err, &le) {
			return Preview{Errors: le.Problems, Warnings: warnings}
		}
		return Preview{Errors: []string{err.Error()}}
	}
	c := eng.Command(st)
	if c.Exe == "" {
		c.Exe = eng.ExeName()
	}
	if eng == engine.Basalt {
		if py, err := a.store.ResolveBasaltPython(st); err == nil {
			c.Python = py.Path
		}
	}
	ini := a.store.LaunchPathExt(p.ID, eng.LaunchExt())
	c.LaunchPath, c.Port, c.Args = ini, st.ServerPort, l.Args
	argv := eng.Argv(c)
	return Preview{OK: true, Ini: l.Ini, IniPath: ini, Argv: argv, CommandLine: CommandLine(argv),
		Warnings: warnings}
}

// CommandLine joins argv for display, quoting arguments with spaces or quotes.
func CommandLine(argv []string) string {
	parts := make([]string, len(argv))
	for i, s := range argv {
		if s == "" || strings.ContainsAny(s, " \t\"") {
			s = `"` + strings.ReplaceAll(s, `"`, `\"`) + `"`
		}
		parts[i] = s
	}
	return strings.Join(parts, " ")
}

// StartServer starts the profile in the background. It returns once the start is accepted;
// the outcome arrives as events (ready / start-failed) and in Status.
func (a *App) StartServer(id string) *Error {
	a.opMu.Lock()
	defer a.opMu.Unlock()
	return a.startLocked(id)
}

func (a *App) startLocked(id string) *Error {
	if a.serverBusy() {
		return errf(409, supervisor.KindBusy, "server is %s", a.sup.State())
	}
	ps, e := a.prepareStart(id)
	if e != nil {
		return e
	}
	return a.launchLocked(ps)
}

// pendingStart is a start that passed every check of prepareStart.
type pendingStart struct {
	req supervisor.Request
	eng engine.Engine
	st  config.Settings
}

// prepareStart runs every check that can refuse a start of id (setup, tuner, profile, validation,
// engine exe, model file, Basalt's Python) and builds the request, without changing anything; a
// switch runs it before it stops the current server, so a refused switch leaves that one running.
func (a *App) prepareStart(id string) (*pendingStart, *Error) {
	if e := a.requireSetup(); e != nil {
		return nil, e
	}
	if a.tunerRunning() {
		return nil, errf(409, KindConflict, "the parameter assistant is running; cancel it first")
	}
	pv, e := a.Profile(id)
	if e != nil {
		return nil, e
	}
	p := pv.Profile
	st := a.Settings()
	eng := engine.ForProfile(&p)
	if err := eng.Validate(&p); err != nil {
		return nil, validationError(err)
	}
	cmd, prepare, e := a.engineCommand(eng, st)
	if e != nil {
		return nil, e
	}
	if !pv.ModelExists {
		return nil, errf(409, KindNoModel, "model file not found: %s", p.ModelPath(st.ModelsDir))
	}
	req := supervisor.Request{Profile: p, ModelsDir: st.ModelsDir, IniPath: a.store.LaunchPathExt(id, eng.LaunchExt()),
		Port: st.ServerPort, Timeout: time.Duration(st.StartupTimeoutSec) * time.Second, Version: a.opt.Version,
		Exe: cmd.Exe, Python: cmd.Python, Prepare: prepare, Engine: eng.Name(), MoE: eng.MoE(p.ModelPath(st.ModelsDir))}
	return &pendingStart{req: req, eng: eng, st: st}, nil
}

// engineCommand is the engine's exe and Python from the settings, and for Basalt what makes the
// runner's Python environment first (supervisor.Request.Prepare; nil = nothing to make).
func (a *App) engineCommand(eng engine.Engine, st config.Settings) (cmd engine.Cmd, prepare func(context.Context, func(string)) (string, error), e *Error) {
	cmd = eng.Command(st)
	if cmd.Exe == "" {
		return cmd, nil, errf(409, KindSetup, "set %s in Settings", eng.ExeName())
	}
	if eng != engine.Basalt {
		return cmd, nil, nil
	}
	py, err := a.store.ResolveBasaltPython(st)
	if err != nil {
		return cmd, nil, errf(500, "", "Basalt's Python requirements: %v", err)
	}
	cmd.Python = py.Path
	if py.Source == config.PySourceRunner && !py.Ready {
		prepare = func(ctx context.Context, log func(string)) (string, error) {
			err := a.pyMaker.Make(ctx, pyenv.RequestFor(py), log)
			if err == nil {
				a.refreshBasaltPy()
			}
			return py.Path, err
		}
	}
	return cmd, prepare, nil
}

// launchLocked applies a checked start (proxy, last profile) and starts the supervisor; the
// server must be stopped. It returns once the start is accepted.
func (a *App) launchLocked(ps *pendingStart) *Error {
	req, eng, st := ps.req, ps.eng, ps.st
	p, id := req.Profile, req.Profile.ID
	a.mu.Lock()
	if st.AutostartProxy && a.proxySrv == nil {
		a.startProxyLocked()
	}
	a.mu.Unlock()
	a.proxy.SetStrict(proxy.Strict{Enabled: p.StrictTools.Enabled, Only: p.StrictTools.Only})
	a.proxy.SetMarker(eng.ToolMarker(eng.Family(p.ModelPath(st.ModelsDir))))
	a.proxy.SetLiveMode(liveMode(eng != engine.Ninfer, eng.BareOptions(p.Options)["spec"]))
	if st.LastProfileID != id {
		if next, err := a.store.UpdateSettings(func(s *config.Settings) { s.LastProfileID = id }); err == nil {
			a.mu.Lock()
			a.settings.LastProfileID = next.LastProfileID
			a.mu.Unlock()
		}
	}
	a.sup.SetServeExe(st.NinferServe)
	accepted := make(chan struct{})
	a.mu.Lock()
	a.accept = accepted
	a.mu.Unlock()
	result := make(chan error, 1)
	go func() {
		_, err := a.sup.Start(req)
		if err != nil {
			var se *supervisor.Error
			if errors.As(err, &se) && se.Kind != supervisor.KindStopped && se.Kind != supervisor.KindBusy {
				a.emit(SrcServer, EvStartFailed, se)
			}
		}
		result <- err
	}()
	select {
	case <-accepted:
		return nil
	case err := <-result:
		a.mu.Lock()
		a.accept = nil
		a.mu.Unlock()
		var se *supervisor.Error
		if errors.As(err, &se) && se.Kind == supervisor.KindBusy {
			return errf(409, se.Kind, "%s", se.Message)
		}
		return nil // failed after it was accepted; reported as an event
	}
}

// StopServer stops the server (or cancels a start) and waits until the process is gone.
func (a *App) StopServer() {
	a.opMu.Lock()
	defer a.opMu.Unlock()
	a.sup.Stop()
}

// RestartServer stops the server and starts id (empty = the profile of the current run). A start
// of id that would be refused is refused before the running server is stopped.
func (a *App) RestartServer(id string) *Error {
	a.opMu.Lock()
	defer a.opMu.Unlock()
	if id == "" {
		if r := a.sup.Status().Run; r != nil {
			id = r.ProfileID
		}
	}
	if id == "" {
		return errf(400, KindInvalid, "profileId is required")
	}
	ps, e := a.prepareStart(id)
	if e != nil {
		return e
	}
	a.sup.Stop()
	if a.serverBusy() { // Stop waits until the process is gone; this only guards the invariant
		return errf(409, supervisor.KindBusy, "server is %s", a.sup.State())
	}
	return a.launchLocked(ps)
}

// KillOrphan kills an inference server (ninfer-serve.exe, basalt.exe) this app did not start that holds the server port.
func (a *App) KillOrphan(ctx context.Context) (*ports.Owner, *Error) {
	a.opMu.Lock()
	defer a.opMu.Unlock()
	if a.serverBusy() {
		return nil, errf(409, KindConflict, "the server is running; stop it instead")
	}
	o, err := a.sup.KillOrphan(ctx, a.Settings().ServerPort)
	if err != nil {
		var se *supervisor.Error
		if errors.As(err, &se) && se.Kind == supervisor.KindNoOrphan {
			return nil, errf(404, se.Kind, "%s", se.Message)
		}
		return o, errf(500, "", "%v", err)
	}
	return o, nil
}

// ProxyStatus describes the client-facing proxy.
type ProxyStatus struct {
	Listening bool        `json:"listening"`
	Port      int         `json:"port"`
	URL       string      `json:"url"`
	Error     string      `json:"error,omitempty"`
	Stats     proxy.Stats `json:"stats"`
}

// Status is everything the header and stats need.
type Status struct {
	Version   string            `json:"version"`
	ConfigDir string            `json:"configDir"`
	Server    supervisor.Status `json:"server"`
	Proxy     ProxyStatus       `json:"proxy"`
	Settings  config.Settings   `json:"settings"`
	Setup     Setup             `json:"setup"`
	NewModels []string          `json:"newModels"`
	Orphan    *ports.Owner      `json:"orphan,omitempty"`
	Tuning    bool              `json:"tuning"` // the parameter assistant is running
	// Host is the host RAM read at request time (Stage 25.4), so the Memory tile has a value
	// while no server runs; only in the full status (withOrphan), left out when the read fails.
	Host *sysmem.HostMem `json:"host,omitempty"`
}

// Status returns the current state; withOrphan (the full status of GET /api/status) also reads
// host RAM and looks for a foreign ninfer-serve on the server port when the server is not
// running (may run netstat).
func (a *App) Status(ctx context.Context, withOrphan bool) Status {
	srv := a.sup.Status()
	a.mu.Lock()
	st := Status{Version: a.opt.Version, ConfigDir: a.store.Dir, Server: srv, Settings: a.settings, Setup: a.setup,
		NewModels: append([]string{}, a.newModels...),
		Proxy: ProxyStatus{Listening: a.proxySrv != nil, Port: a.settings.ProxyPort,
			URL: ProxyURL(a.settings.ProxyPort), Error: a.proxyErr}}
	a.mu.Unlock()
	st.Proxy.Stats = a.proxy.Stats()
	st.Tuning = a.tunerRunning()
	if withOrphan {
		if h, err := a.hostMem(); err == nil {
			st.Host = &h
		}
	}
	if withOrphan && (srv.State == supervisor.Stopped || srv.State == supervisor.Failed) {
		if o, err := a.sup.Orphan(ctx, st.Settings.ServerPort); err == nil {
			st.Orphan = o
		}
	}
	return st
}

// LogTail returns the last n server output lines.
func (a *App) LogTail(n int) []string { return a.sup.LogTail(n) }

// startProxyLocked listens on the proxy port; a failure is recorded and emitted. Holds a.mu.
func (a *App) startProxyLocked() {
	if a.proxySrv != nil || a.closed {
		return
	}
	port := a.settings.ProxyPort
	ln, err := net.Listen("tcp", net.JoinHostPort(ports.Host, strconv.Itoa(port)))
	if err != nil {
		a.proxyErr = err.Error()
		a.emit(SrcProxy, EvProxyListenErr, map[string]any{"port": port, "message": err.Error()})
		return
	}
	srv := &http.Server{Handler: a.proxy, ReadHeaderTimeout: 30 * time.Second}
	go srv.Serve(ln)
	a.proxySrv, a.proxyErr = srv, ""
	a.emit(SrcProxy, EvProxyListen, map[string]any{"port": port, "url": ProxyURL(port)})
}

func (a *App) stopProxyLocked() {
	if a.proxySrv != nil {
		a.proxySrv.Close()
		a.proxySrv = nil
	}
}

// Shutdown stops the server and the proxy and closes all subscriptions.
func (a *App) Shutdown() {
	a.opMu.Lock()
	defer a.opMu.Unlock()
	a.sup.Stop()
	a.mu.Lock()
	wasClosed := a.closed
	a.closed = true
	a.mu.Unlock()
	a.CancelTuner()
	a.cancelPrepare()
	a.stopVRAMPoller()
	a.metrics.wg.Wait()
	a.mu.Lock()
	a.stopProxyLocked()
	a.mu.Unlock()
	if !wasClosed {
		close(a.flushNow) // write pending failure records now
	}
	a.pending.Wait()
	// the poller has ended (wg.Wait above): energy of a late sample goes to the store now
	a.pushPendingEnergy()
	if err := a.usage.Close(); err != nil { // after the server stopped: no more requests
		a.usageError(err)
	}
	a.bus.close()
}

type bus struct {
	mu     sync.Mutex
	subs   map[chan Event]struct{}
	closed bool
}

func (b *bus) publish(e Event) {
	b.mu.Lock()
	defer b.mu.Unlock()
	for ch := range b.subs {
		select {
		case ch <- e:
		default: // slow reader: drop
		}
	}
}

func (b *bus) subscribe(n int) (<-chan Event, func()) {
	ch := make(chan Event, n)
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.closed {
		close(ch)
		return ch, func() {}
	}
	b.subs[ch] = struct{}{}
	var once sync.Once
	return ch, func() {
		once.Do(func() {
			b.mu.Lock()
			defer b.mu.Unlock()
			if _, ok := b.subs[ch]; ok {
				delete(b.subs, ch)
				close(ch)
			}
		})
	}
}

func (b *bus) close() {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.closed = true
	for ch := range b.subs {
		delete(b.subs, ch)
		close(ch)
	}
}

// liveMode returns how the proxy turns the stream chunks of a profile into tokens (Stage 24.10).
// An unset spec is the server's default, so it may be a drafter.
func liveMode(basalt bool, spec any) proxy.LiveMode {
	switch {
	case basalt || spec == "none":
		return proxy.LiveExact
	case spec == "dspark": // drafts only while one request decodes
		return proxy.LiveLearnSolo
	}
	return proxy.LiveLearn
}
