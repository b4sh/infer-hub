// Package supervisor runs one ninfer-serve process: launch file, port check, spawn, readiness,
// startup timeout, OOM context step-down, stop (process-tree kill), crash detection and orphans.
//
// States: stopped → starting → ready → stopping → stopped; starting/ready → failed.
package supervisor

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"net/http"
	"os"
	"os/exec"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"

	"infer-hub/internal/config"
	"infer-hub/internal/engine"
	"infer-hub/internal/launch"
	"infer-hub/internal/logparse"
	"infer-hub/internal/ports"
	"infer-hub/internal/winproc"
)

type State string

const (
	Stopped  State = "stopped"
	Starting State = "starting"
	Ready    State = "ready"
	Stopping State = "stopping"
	Failed   State = "failed"
)

const (
	DefaultContext   = 8192 // assumed context when the profile has no max-context (reported, step-down base)
	DefaultTimeout   = 120 * time.Second
	DefaultKillGrace = 3 * time.Second
	logLines         = 2000
	maxLine          = 64 << 10
)

// Error kinds.
const (
	KindBusy           = "busy"            // a server is already starting/running/stopping
	KindPortBusy       = "port-busy"       // something listens on the server port
	KindInvalidProfile = "invalid-profile" // profile or options rejected
	KindLaunchFile     = "launch-file"     // launch file could not be written
	KindSpawn          = "spawn"           // the exe could not be started
	KindOOM            = "oom"             // out of GPU memory (after step-down, if enabled)
	KindFatal          = "fatal"           // the server printed ERROR and exited
	KindExit           = "exit"            // the server exited before it was ready
	KindTimeout        = "timeout"         // not ready within the startup timeout
	KindStopped        = "stopped"         // start cancelled by Stop
	KindCrashed        = "crashed"         // a ready server exited unexpectedly
	KindNoOrphan       = "no-orphan"       // KillOrphan found nothing it may kill
	KindPrepare        = "prepare"         // Request.Prepare failed (Basalt's Python environment)
)

// Error is a supervisor failure with a machine-readable kind.
type Error struct {
	Kind     string        `json:"kind"`
	Message  string        `json:"message"`
	Owner    *ports.Owner  `json:"owner,omitempty"`    // port-busy
	OOM      *logparse.OOM `json:"oom,omitempty"`      // oom
	Problems []string      `json:"problems,omitempty"` // invalid-profile
}

func (e *Error) Error() string { return e.Message }

// StepDown is one automatic context reduction after an OOM.
type StepDown struct {
	From     int  `json:"from"`
	To       int  `json:"to"`
	ShortMiB *int `json:"shortMiB,omitempty"`
}

// Event types passed to Options.OnEvent.
const (
	EvState    = "state"        // State
	EvSpawn    = "spawn"        // PID, Argv, Context
	EvLog      = "log"          // Line
	EvServer   = "server-event" // Server (parsed line)
	EvStepDown = "step-down"    // StepDown
	EvReady    = "ready"        // URL, Context
	EvExit     = "exit"         // PID, Code
	EvStep     = "step"         // Line = Run.Step ("" when the step ended)
)

type Event struct {
	Type     string          `json:"type"`
	At       time.Time       `json:"at"`
	State    State           `json:"state,omitempty"`
	PID      int             `json:"pid,omitempty"`
	Argv     []string        `json:"argv,omitempty"`
	Line     string          `json:"line,omitempty"`
	Server   *logparse.Event `json:"server,omitempty"`
	StepDown *StepDown       `json:"stepDown,omitempty"`
	URL      string          `json:"url,omitempty"`
	Context  int             `json:"context,omitempty"`
	Code     int             `json:"code,omitempty"`
	Err      *Error          `json:"error,omitempty"`
}

type Options struct {
	ServeExe    string                            // ninfer-serve.exe; the process runs with cwd = its directory
	Env         []string                          // process environment; nil = inherit
	OnEvent     func(Event)                       // called synchronously from supervisor goroutines; keep it fast
	KillGrace   time.Duration                     // how long a server that printed ERROR may take to exit by itself
	OrphanImage string                            // image name an orphan must have; "" = the engines' exe names
	Processes   func() ([]winproc.Process, error) // process snapshot for orphan trees; nil = winproc.Processes
}

// Request is one start.
type Request struct {
	Profile   config.Profile
	ModelsDir string
	IniPath   string // <config>/launch/<profile-id>.ini, rewritten before every attempt
	Port      int
	Timeout   time.Duration // per attempt; 0 = DefaultTimeout
	Version   string        // for the launch file header
	// Exe overrides Options.ServeExe (Basalt: basalt.exe); Python is Basalt's --python.
	Exe    string
	Python string
	// Engine names the engine ("ninfer", "basalt") for Run.Engine (the UI's Monitor).
	Engine string
	// MoE is the started model file's MoE / dense (Stage 39; nil = unknown) for Run.MoE.
	MoE *bool
	// Prepare, when set, runs before the first attempt (state starting, Run.Step = PrepareStep)
	// and returns the Python to use instead of Python. Its lines go to the log like server
	// output; Stop cancels its context. Its time does not count against Timeout.
	Prepare func(ctx context.Context, log func(string)) (python string, err error)
	// Ctx, when set, stops this run (start or running server) once it is done, like Stop. A
	// cancel before Start is called makes the start fail with KindStopped.
	Ctx context.Context
}

// PrepareStep is Run.Step while Request.Prepare runs.
const PrepareStep = "preparing Python"

// Result of a successful start.
type Result struct {
	URL            string     `json:"url"`
	Context        int        `json:"context"`
	InitialContext int        `json:"initialContext"`
	StepDowns      []StepDown `json:"stepDowns"`
}

// Run describes the current (or last) start and what the server reported since.
type Run struct {
	ProfileID      string         `json:"profileId"`
	Engine         string         `json:"engine,omitempty"`
	Model          string         `json:"model,omitempty"` // the profile's model file as started (Stage 39 review)
	MoE            *bool          `json:"moe,omitempty"`   // Stage 39: of the file started; absent = unknown
	Options        map[string]any `json:"options"`         // Stage 39.7: as started, normalized; {} when none (not absent: the UI would fall back to the profile)
	Port           int            `json:"port"`
	IniPath        string         `json:"iniPath"`
	Argv           []string       `json:"argv,omitempty"`
	StartedAt      time.Time      `json:"startedAt"`
	Step           string         `json:"step,omitempty"` // PrepareStep while Request.Prepare runs
	ReadyAt        *time.Time     `json:"readyAt,omitempty"`
	URL            string         `json:"url,omitempty"`
	Context        int            `json:"context"`
	InitialContext int            `json:"initialContext"`
	StepDowns      []StepDown     `json:"stepDowns"`
	KVTokens       int            `json:"kvTokens,omitempty"`
	FreeMiB        *float64       `json:"freeMiB,omitempty"`
	Requests       int            `json:"requests"`
	ToolCalls      int            `json:"toolCalls"`
	ToolMarkup     int            `json:"toolMarkup"`
	LastDecodeTokS float64        `json:"lastDecodeTokS,omitempty"`
	MeanDecodeTokS float64        `json:"meanDecodeTokS,omitempty"`
	SpecAccepted   int            `json:"specAccepted"` // summed over requests (dspark etc.)
	SpecDrafted    int            `json:"specDrafted"`
	// Basalt (§3.4): last request's draft acceptance and expert cache hit (%), Monitor warnings
	// (RAM guard, start retry) and the last one's text.
	LastAcceptPct    *float64 `json:"lastAcceptPct,omitempty"`
	LastExpertHitPct *float64 `json:"lastExpertHitPct,omitempty"`
	Warnings         int      `json:"warnings"`
	LastWarning      string   `json:"lastWarning,omitempty"`
	decodeSum        float64
	decodeN          int
}

// runOptions is a copy of p's options under the names the engine reads.
func runOptions(p config.Profile) map[string]any {
	if out := engine.ForProfile(&p).BareOptions(p.Options); out != nil {
		return out
	}
	return map[string]any{}
}

func copyBool(b *bool) *bool {
	if b == nil {
		return nil
	}
	v := *b
	return &v
}

type Status struct {
	State     State  `json:"state"`
	PID       int    `json:"pid,omitempty"`
	LastError *Error `json:"lastError,omitempty"`
	Run       *Run   `json:"run,omitempty"`
}

type Supervisor struct {
	opt Options

	mu       sync.Mutex
	state    State
	cur      *proc
	run      *Run
	lastErr  *Error
	quit     chan struct{}
	quitOnce *sync.Once
	runDone  chan struct{}
	logs     []string
	logHead  int
}

func New(o Options) *Supervisor {
	if o.KillGrace <= 0 {
		o.KillGrace = DefaultKillGrace
	}
	return &Supervisor{opt: o, state: Stopped}
}

// SetServeExe takes effect on the next start.
func (s *Supervisor) SetServeExe(exe string) {
	s.mu.Lock()
	s.opt.ServeExe = exe
	s.mu.Unlock()
}

func (s *Supervisor) emit(e Event) {
	if s.opt.OnEvent == nil {
		return
	}
	e.At = time.Now()
	defer func() { recover() }() // a listener must not break the supervisor
	s.opt.OnEvent(e)
}

func (s *Supervisor) setState(st State) {
	s.mu.Lock()
	changed := s.state != st
	s.state = st
	s.mu.Unlock()
	if changed {
		s.emit(Event{Type: EvState, State: st})
	}
}

func (s *Supervisor) State() State {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.state
}

// Status returns a copy of the current state and run.
func (s *Supervisor) Status() Status {
	s.mu.Lock()
	defer s.mu.Unlock()
	st := Status{State: s.state, LastError: s.lastErr}
	if s.cur != nil {
		st.PID = s.cur.pid
	}
	if s.run != nil {
		r := *s.run
		r.StepDowns = append([]StepDown{}, r.StepDowns...)
		r.Argv = append([]string(nil), r.Argv...)
		r.Options = maps.Clone(r.Options)
		st.Run = &r
	}
	return st
}

// AddProxyToolCalls adds tool calls the proxy counted in a response to the current run when
// its engine does not log them (Basalt); a no-op otherwise or without a run.
func (s *Supervisor) AddProxyToolCalls(n int) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if n <= 0 || s.cur == nil || s.cur.run == nil || s.cur.eng.LogsToolCalls() {
		return
	}
	s.cur.run.ToolCalls += n
}

// LogTail returns up to n of the last server output lines.
func (s *Supervisor) LogTail(n int) []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	all := append(append([]string{}, s.logs[s.logHead:]...), s.logs[:s.logHead]...)
	if n >= 0 && n < len(all) {
		all = all[len(all)-n:]
	}
	return all
}

func (s *Supervisor) addLog(line string) {
	if len(s.logs) < logLines {
		s.logs = append(s.logs, line)
		return
	}
	s.logs[s.logHead] = line
	s.logHead = (s.logHead + 1) % logLines
}

// Start launches the server and blocks until it is ready or the start failed. A start can be
// cancelled with Stop (error kind "stopped").
func (s *Supervisor) Start(req Request) (*Result, error) {
	s.mu.Lock()
	if s.state == Starting || s.state == Ready || s.state == Stopping {
		st := s.state
		s.mu.Unlock()
		return nil, &Error{Kind: KindBusy, Message: "server is " + string(st)}
	}
	quit, done := make(chan struct{}), make(chan struct{})
	s.quit, s.quitOnce, s.runDone = quit, &sync.Once{}, done
	s.lastErr = nil
	s.run = &Run{ProfileID: req.Profile.ID, Engine: req.Engine, Model: req.Profile.Model, MoE: copyBool(req.MoE),
		Options: runOptions(req.Profile), Port: req.Port, IniPath: req.IniPath, StartedAt: time.Now(), StepDowns: []StepDown{}}
	s.mu.Unlock()
	s.setState(Starting)

	type outcome struct {
		res *Result
		err *Error
	}
	resc := make(chan outcome, 1)
	stopOnCancel := func() bool { return false }
	if req.Ctx != nil {
		// bound to this run: a later run of the same supervisor is not stopped by it
		stopOnCancel = context.AfterFunc(req.Ctx, s.Stop)
	}
	go func() {
		defer close(done)
		defer stopOnCancel()
		res, p, err := s.startAttempts(req, quit)
		if err != nil {
			s.mu.Lock()
			if err.Kind != KindStopped {
				s.lastErr = err
			}
			s.mu.Unlock()
			if err.Kind == KindStopped {
				s.setState(Stopped)
			} else {
				s.setState(Failed)
			}
			resc <- outcome{nil, err}
			return
		}
		now := time.Now()
		s.mu.Lock()
		s.run.ReadyAt, s.run.URL = &now, res.URL
		s.mu.Unlock()
		s.setState(Ready)
		s.emit(Event{Type: EvReady, URL: res.URL, Context: res.Context})
		resc <- outcome{res, nil}

		select {
		case <-quit:
		case <-p.done:
		}
		select {
		case <-quit: // stop requested (maybe while the process was exiting by itself)
			killTree(p)
			<-p.done
			s.setState(Stopped)
		default:
			e := &Error{Kind: KindCrashed, Message: fmt.Sprintf("%s exited unexpectedly with code %d", exeLabel(p.eng), p.code)}
			s.mu.Lock()
			s.lastErr = e
			s.mu.Unlock()
			s.setState(Failed)
		}
	}()
	o := <-resc
	if o.err != nil {
		return nil, o.err
	}
	return o.res, nil
}

// Stop cancels a start or kills the running server and waits until the process is gone.
func (s *Supervisor) Stop() {
	s.mu.Lock()
	quit, once, done := s.quit, s.quitOnce, s.runDone
	active := s.state == Starting || s.state == Ready
	s.mu.Unlock()
	if done == nil {
		return
	}
	if active {
		s.setState(Stopping)
	}
	once.Do(func() { close(quit) })
	<-done
}

// Restart stops the server (if any) and starts it again.
func (s *Supervisor) Restart(req Request) (*Result, error) {
	s.Stop()
	return s.Start(req)
}

// contextOf returns the profile's max-context; set is false when the profile has none, in which
// case DefaultContext is returned and the launch file gets no max-context until a step-down.
func contextOf(p *config.Profile, key string) (n int, set, ok bool) {
	n, ok = contextValue(p, key)
	_, set = p.Options[key]
	return n, set, ok
}

// waitContext waits up to d for Run.Context to be set from the log (or quit).
func (s *Supervisor) waitContext(quit <-chan struct{}, d time.Duration) {
	deadline := time.Now().Add(d)
	for time.Now().Before(deadline) {
		s.mu.Lock()
		known := s.run.Context > 0
		s.mu.Unlock()
		if known {
			return
		}
		select {
		case <-quit:
			return
		case <-time.After(20 * time.Millisecond):
		}
	}
}

// ctxText is " (N tokens)", or "" when N is not known.
func ctxText(n int) string {
	if n <= 0 {
		return ""
	}
	return fmt.Sprintf(" (%d tokens)", n)
}

func contextValue(p *config.Profile, key string) (int, bool) {
	v, ok := p.Options[key]
	if !ok {
		return DefaultContext, true
	}
	switch x := v.(type) {
	case int:
		return x, true
	case int64:
		return int(x), true
	case json.Number:
		n, err := strconv.Atoi(string(x))
		return n, err == nil
	case float64:
		return int(x), x == math.Trunc(x)
	}
	return 0, false
}

func (s *Supervisor) startAttempts(req Request, quit <-chan struct{}) (*Result, *proc, *Error) {
	p := &req.Profile
	if err := p.Validate(); err != nil {
		return nil, nil, &Error{Kind: KindInvalidProfile, Message: err.Error()}
	}
	eng := engine.ForProfile(p)
	p.Options = eng.NormalizeOptions(p.Options) // a new map: req's caller keeps its own
	if err := eng.Validate(p); err != nil {
		var le *launch.Error
		if errors.As(err, &le) {
			return nil, nil, &Error{Kind: KindInvalidProfile, Message: err.Error(), Problems: le.Problems}
		}
		return nil, nil, &Error{Kind: KindInvalidProfile, Message: err.Error()}
	}
	ctxKey := eng.ContextKey()
	ctxTokens, ctxSet, ok := contextOf(p, ctxKey)
	// without a context the engine picks itself (llama.cpp: fit's choice or the model's trained
	// context, 1M for some), stepping down from there would take hundreds of tries: no step-down
	enginePicks := false
	if n, own := eng.UnsetContext(p, req.ModelsDir); !ctxSet && own {
		ctxTokens, enginePicks = n, true // n 0: not known until the server logs it (capacity line)
	}
	if !ok { // not a whole number: passed as it is, the engine decides (§3.6)
		ctxTokens, ctxSet, enginePicks = 0, false, true
	}
	if !ports.IsFree(req.Port) {
		e := &Error{Kind: KindPortBusy, Message: fmt.Sprintf("port %d is in use", req.Port)}
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		o, _ := s.Orphan(ctx, req.Port) // a server tree: its root, so the UI offers Kill
		if o == nil {
			o, _ = ports.FindOwner(ctx, req.Port)
		}
		if o != nil {
			e.Owner = o
			img := o.Image
			if img == "" {
				img = "a process"
			}
			e.Message += fmt.Sprintf(" by %s (PID %d)", img, o.PID)
		}
		return nil, nil, e
	}
	if req.Prepare != nil {
		py, err := s.prepare(req.Prepare, quit)
		if err != nil {
			return nil, nil, err
		}
		req.Python = py
	}
	timeout := req.Timeout
	if timeout <= 0 {
		timeout = DefaultTimeout
	}
	s.mu.Lock()
	s.run.Context, s.run.InitialContext = ctxTokens, ctxTokens
	exe := s.opt.ServeExe
	s.mu.Unlock()
	if req.Exe != "" {
		exe = req.Exe
	}
	sd := p.ContextStepDown
	initialCtx := ctxTokens

	for {
		select {
		case <-quit:
			return nil, nil, &Error{Kind: KindStopped, Message: "start cancelled"}
		default:
		}
		in := launch.Input{Profile: p, ModelsDir: req.ModelsDir, Version: req.Version, Now: time.Now(), Port: req.Port}
		if ctxSet || ctxTokens != initialCtx {
			// without a max-context the file matches the preview (the engine's default) until a
			// step-down needs an explicit value
			in.Overrides = map[string]any{ctxKey: ctxTokens}
		}
		if _, err := eng.Build(in); err != nil {
			var le *launch.Error
			if errors.As(err, &le) {
				return nil, nil, &Error{Kind: KindInvalidProfile, Message: err.Error(), Problems: le.Problems}
			}
			return nil, nil, &Error{Kind: KindInvalidProfile, Message: err.Error()}
		}
		l, werr := eng.Write(in, req.IniPath)
		if werr != nil {
			return nil, nil, &Error{Kind: KindLaunchFile, Message: "cannot write launch file: " + werr.Error()}
		}
		argv := eng.Argv(engine.Cmd{Exe: exe, LaunchPath: req.IniPath, Port: req.Port, Python: req.Python, Args: l.Args})
		s.mu.Lock()
		s.run.Argv, s.run.Context = argv, ctxTokens
		s.mu.Unlock()

		url, pr, err := s.attempt(eng, argv, req.Port, ctxTokens, timeout, quit)
		if err == nil && enginePicks && ctxTokens == 0 {
			// ready by /health can come before the log goroutine reads the context line
			// (n_ctx_slot, logged before the load ends): wait a little for it
			s.waitContext(quit, 2*time.Second)
		}
		if err == nil {
			s.mu.Lock()
			res := &Result{URL: url, Context: s.run.Context, InitialContext: s.run.InitialContext,
				StepDowns: append([]StepDown{}, s.run.StepDowns...)}
			s.mu.Unlock()
			return res, pr, nil
		}
		if err.Kind == KindOOM && sd.Enabled && eng.StepDown(p.Options) && !enginePicks && ctxTokens-sd.Step >= sd.Min {
			step := StepDown{From: ctxTokens, To: ctxTokens - sd.Step}
			if err.OOM != nil {
				step.ShortMiB = err.OOM.ShortMiB
			}
			s.mu.Lock()
			s.run.StepDowns = append(s.run.StepDowns, step)
			s.mu.Unlock()
			s.emit(Event{Type: EvStepDown, StepDown: &step})
			ctxTokens = step.To
			continue
		}
		if err.Kind == KindOOM {
			if enginePicks {
				err.Message = fmt.Sprintf("not enough GPU memory for the server's own context%s; set %s in the profile: %s", ctxText(ctxTokens), ctxKey, err.Message)
			} else if !eng.StepDown(p.Options) {
				err.Message = fmt.Sprintf("not enough GPU memory for %d tokens: %s", ctxTokens, err.Message)
			} else if sd.Enabled {
				err.Message = fmt.Sprintf("not enough GPU memory even at %d tokens (minimum %d): %s", ctxTokens, sd.Min, err.Message)
			} else {
				err.Message = fmt.Sprintf("not enough GPU memory for %d tokens (step-down disabled): %s", ctxTokens, err.Message)
			}
		}
		return nil, nil, err
	}
}

// prepare runs Request.Prepare with Run.Step set; quit cancels it (KindStopped).
func (s *Supervisor) prepare(f func(context.Context, func(string)) (string, error), quit <-chan struct{}) (string, *Error) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	stop := make(chan struct{})
	defer close(stop)
	go func() {
		select {
		case <-quit:
			cancel()
		case <-stop:
		}
	}()
	s.mu.Lock()
	s.run.Step = PrepareStep
	s.mu.Unlock()
	s.emit(Event{Type: EvStep, Line: PrepareStep})
	py, err := f(ctx, func(line string) {
		s.mu.Lock()
		s.addLog(line)
		s.mu.Unlock()
		s.emit(Event{Type: EvLog, Line: line})
	})
	s.mu.Lock()
	s.run.Step = ""
	s.mu.Unlock()
	s.emit(Event{Type: EvStep})
	select {
	case <-quit:
		return "", &Error{Kind: KindStopped, Message: "start cancelled"}
	default:
	}
	if err != nil {
		return "", &Error{Kind: KindPrepare, Message: err.Error()}
	}
	return py, nil
}

// proc is one spawned server process.
type proc struct {
	eng   engine.Engine // parses the output
	base  string        // http://127.0.0.1:<port>, the URL of a ready event without one
	cmd   *exec.Cmd
	pid   int
	run   *Run
	done  chan struct{} // closed when the process has exited and its output is drained
	code  int
	ready chan string   // ready URL
	erred chan struct{} // closed on the first ERROR line

	mu       sync.Mutex
	oom      *logparse.Event
	errs     []string
	erroOnce sync.Once
}

// attempt runs one process until it is ready (returns the URL and keeps it running) or gone.
func (s *Supervisor) attempt(eng engine.Engine, argv []string, port, ctxTokens int, timeout time.Duration, quit <-chan struct{}) (string, *proc, *Error) {
	p, err := s.spawn(eng, argv, fmt.Sprintf("http://127.0.0.1:%d", port))
	if err != nil {
		return "", nil, &Error{Kind: KindSpawn, Message: "cannot start " + exeLabel(eng) + ": " + err.Error()}
	}
	s.emit(Event{Type: EvSpawn, PID: p.pid, Argv: argv, Context: ctxTokens})
	if path := eng.HealthPath(); path != "" {
		stopPoll := make(chan struct{})
		defer close(stopPoll)
		go pollHealth(p, p.base+path, stopPoll)
	}
	timer := time.NewTimer(timeout)
	defer timer.Stop()
	var grace <-chan time.Time
	erred := p.erred
	timedOut, stopped := false, false
	for {
		select {
		case url := <-p.ready:
			select {
			case <-quit: // Stop raced with ready
				killTree(p)
				<-p.done
				return "", nil, &Error{Kind: KindStopped, Message: "start cancelled"}
			default:
			}
			return url, p, nil
		case <-erred: // the process normally exits by itself after a startup error; make sure it does
			erred = nil
			grace = time.After(s.opt.KillGrace)
		case <-grace:
			grace = nil
			killTree(p)
		case <-timer.C:
			timedOut = true
			killTree(p)
		case <-quit:
			if !stopped {
				stopped = true
				killTree(p)
			}
			quit = nil
		case <-p.done:
			select {
			case url := <-p.ready:
				if !stopped {
					return url, p, nil // exited right after ready; the crash watcher reports it
				}
			default:
			}
			return "", nil, p.failure(stopped, timedOut, timeout)
		}
	}
}

func (p *proc) failure(stopped, timedOut bool, timeout time.Duration) *Error {
	p.mu.Lock()
	defer p.mu.Unlock()
	switch {
	case stopped:
		return &Error{Kind: KindStopped, Message: "start cancelled"}
	case timedOut:
		return &Error{Kind: KindTimeout, Message: fmt.Sprintf("%s not ready after %s", exeLabel(p.eng), timeout)}
	case p.oom != nil:
		return &Error{Kind: KindOOM, Message: p.oom.Message, OOM: p.oom.OOM}
	case len(p.errs) > 0:
		return &Error{Kind: KindFatal, Message: strings.Join(failureLines(p.errs), "\n")}
	}
	return &Error{Kind: KindExit, Message: fmt.Sprintf("%s exited with code %d before it was ready", exeLabel(p.eng), p.code)}
}

// failureLines drops ninfer's "startup failed | <phase> | <time>" lines when another error line
// tells why (Stage 42.5): the first line is what the log and the page show.
func failureLines(errs []string) []string {
	var out []string
	for _, e := range errs {
		if !strings.HasPrefix(e, "startup failed | ") {
			out = append(out, e)
		}
	}
	if len(out) == 0 {
		return errs
	}
	return out
}

// exeLabel names the server in messages ("ninfer-serve", "basalt").
func exeLabel(eng engine.Engine) string { return strings.TrimSuffix(eng.ExeName(), ".exe") }

// pollHealth reports ready on the first 200 from url whose JSON body does not say
// `"loaded": false` (Basalt: 503 at first, then 200 with loaded false / loading true while the
// weights load, seen in 21.10; §3.4).
func pollHealth(p *proc, url string, stop <-chan struct{}) {
	client := &http.Client{Timeout: time.Second}
	t := time.NewTicker(100 * time.Millisecond)
	defer t.Stop()
	for {
		select {
		case <-stop:
			return
		case <-p.done:
			return
		case <-t.C:
		}
		resp, err := client.Get(url)
		if err != nil {
			continue
		}
		var body struct {
			Loaded *bool `json:"loaded"`
		}
		raw, _ := io.ReadAll(io.LimitReader(resp.Body, 64<<10))
		resp.Body.Close()
		json.Unmarshal(raw, &body)
		if resp.StatusCode == http.StatusOK && (body.Loaded == nil || *body.Loaded) {
			select {
			case p.ready <- p.base:
			default:
			}
			return
		}
	}
}

func (s *Supervisor) spawn(eng engine.Engine, argv []string, base string) (*proc, error) {
	r, w, err := os.Pipe()
	if err != nil {
		return nil, err
	}
	cmd := winproc.HideWindow(exec.Command(argv[0], argv[1:]...))
	cmd.Dir = eng.Dir(argv[0])
	cmd.Env = eng.Env(s.opt.Env)
	cmd.Stdout, cmd.Stderr = w, w
	if err := cmd.Start(); err != nil {
		r.Close()
		w.Close()
		return nil, err
	}
	w.Close()
	s.mu.Lock()
	p := &proc{eng: eng, base: base, cmd: cmd, pid: cmd.Process.Pid, run: s.run, done: make(chan struct{}),
		ready: make(chan string, 1), erred: make(chan struct{})}
	s.cur = p
	s.mu.Unlock()

	drained := make(chan struct{})
	go func() {
		defer close(drained)
		defer r.Close()
		readLines(r, func(line string) { s.onLine(p, line) })
	}()
	go func() {
		cmd.Wait()
		select { // the pipe closes with the process unless a child process inherited it
		case <-drained:
		case <-time.After(5 * time.Second):
		}
		p.code = cmd.ProcessState.ExitCode()
		s.mu.Lock()
		if s.cur == p {
			s.cur = nil
		}
		s.mu.Unlock()
		s.emit(Event{Type: EvExit, PID: p.pid, Code: p.code})
		close(p.done)
	}()
	return p, nil
}

// readLines calls fn for every line (without CR/LF); lines longer than maxLine are cut.
// It reads until EOF: the server blocks writing its log if nobody drains the pipe.
func readLines(r io.Reader, fn func(string)) {
	br := bufio.NewReaderSize(r, 16<<10)
	var buf []byte
	for {
		chunk, err := br.ReadSlice('\n')
		if len(buf) < maxLine {
			buf = append(buf, chunk[:min(len(chunk), maxLine-len(buf))]...)
		}
		if err == bufio.ErrBufferFull {
			continue
		}
		if len(buf) > 0 || err == nil {
			fn(strings.TrimRight(string(buf), "\r\n"))
		}
		buf = buf[:0]
		if err != nil {
			return
		}
	}
}

func (s *Supervisor) onLine(p *proc, line string) {
	ev := p.eng.Parse(line)
	s.mu.Lock()
	s.addLog(line)
	if ev != nil && p.run != nil {
		r := p.run
		switch ev.Kind {
		case logparse.KindCapacity:
			r.KVTokens = ev.Capacity.KVTokens
			if r.Context == 0 { // the engine picked it (llama.cpp's fit without ctx-size)
				r.Context = ev.Capacity.KVTokens
				if r.InitialContext == 0 {
					r.InitialContext = r.Context
				}
			}
			if f := ev.Capacity.FreeMiB; f >= 0 { // llama.cpp does not log it (-1)
				r.FreeMiB = &f
			}
		case logparse.KindRequestDone:
			r.Requests++
			r.ToolCalls += ev.Request.ToolCalls
			r.SpecAccepted += ev.Request.SpecAccepted
			r.SpecDrafted += ev.Request.SpecDrafted
			if d := ev.Request.DecodeTokS; d > 0 {
				r.decodeSum += d
				r.decodeN++
				r.LastDecodeTokS = d
				r.MeanDecodeTokS = math.Round(r.decodeSum/float64(r.decodeN)*10) / 10
			}
			if ev.Request.AcceptPct != nil {
				r.LastAcceptPct = ev.Request.AcceptPct
			}
			if ev.Request.ExpertHitPct != nil {
				r.LastExpertHitPct = ev.Request.ExpertHitPct
			}
		case logparse.KindMonitorWarn:
			r.Warnings++
			r.LastWarning = ev.Message
		case logparse.KindToolMarkup:
			r.ToolMarkup++
		}
	}
	s.mu.Unlock()

	s.emit(Event{Type: EvLog, PID: p.pid, Line: line})
	if ev == nil {
		return
	}
	s.emit(Event{Type: EvServer, PID: p.pid, Server: ev})
	switch ev.Kind {
	case logparse.KindReady:
		url := ev.Ready.URL
		if url == "" {
			url = p.base
		}
		select {
		case p.ready <- url:
		default:
		}
	case logparse.KindOOM, logparse.KindError:
		p.mu.Lock()
		if ev.Kind == logparse.KindOOM {
			if p.oom == nil { // only the first OOM line carries need/free numbers
				p.oom = ev
			}
		} else {
			p.errs = append(p.errs, ev.Message)
		}
		p.mu.Unlock()
		p.erroOnce.Do(func() { close(p.erred) })
	}
}

func killTree(p *proc) { killPID(p.pid, p.cmd.Process) }

// killPID kills the process tree (taskkill /T /F on Windows).
func killPID(pid int, proc *os.Process) {
	if runtime.GOOS == "windows" {
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		winproc.HideWindow(exec.CommandContext(ctx, "taskkill", "/PID", strconv.Itoa(pid), "/T", "/F")).Run()
	}
	if proc != nil {
		proc.Kill() // fallback; harmless when already gone
	} else if pr, err := os.FindProcess(pid); err == nil {
		pr.Kill()
	}
}

// orphanImage reports whether a port owner's image may be an orphan: an engine's server
// (ninfer-serve.exe, basalt.exe) or Options.OrphanImage when set.
func (s *Supervisor) orphanImage(image string) bool {
	if s.opt.OrphanImage != "" {
		return strings.EqualFold(image, s.opt.OrphanImage)
	}
	for _, e := range engine.All() {
		if strings.EqualFold(image, e.ExeName()) {
			return true
		}
	}
	return false
}

// pythonImage is the interpreter Basalt runs its server in (basalt.exe → python.exe →
// python.exe → engine basalt.exe; the second python.exe listens, SPEC §3.4).
const pythonImage = "python.exe"

// serverRoot finds the server tree that owns a listening process: o itself when it is an
// engine's exe, or for Basalt the top of the chain basalt.exe → python.exe … → o. A python.exe
// counts only with a basalt.exe (engine image) above or directly below it, so another Python
// program on the port is never offered. ok is false when o is not an inference server.
func (s *Supervisor) serverRoot(o ports.Owner, procs []winproc.Process) (root ports.Owner, ok bool) {
	if s.orphanImage(o.Image) {
		return o, true
	}
	if !strings.EqualFold(o.Image, pythonImage) {
		return ports.Owner{}, false
	}
	byPID := make(map[int]winproc.Process, len(procs))
	for _, p := range procs {
		byPID[p.PID] = p
	}
	engineChild := false
	for _, p := range procs {
		if p.ParentPID == o.PID && p.PID != o.PID && s.orphanImage(p.Image) {
			engineChild = true
		}
	}
	root = o
	seen := map[int]bool{o.PID: true}
	for {
		p, found := byPID[root.PID]
		if !found {
			break
		}
		parent, found := byPID[p.ParentPID]
		if !found || seen[parent.PID] {
			break
		}
		seen[parent.PID] = true
		if strings.EqualFold(parent.Image, pythonImage) {
			root = ports.Owner{PID: parent.PID, Image: parent.Image}
			continue
		}
		if s.orphanImage(parent.Image) {
			return ports.Owner{PID: parent.PID, Image: parent.Image}, true // basalt.exe launcher
		}
		break
	}
	return root, engineChild
}

// Orphan returns the server tree on port when it is an engine's server not started by this
// supervisor (e.g. left over from a crashed app); nil when the port is free or owned by anything
// else. The owner returned is the tree's root (for Basalt the launcher basalt.exe, whose Python
// child listens); KillOrphan kills that tree.
func (s *Supervisor) Orphan(ctx context.Context, port int) (*ports.Owner, error) {
	if ports.IsFree(port) {
		return nil, nil
	}
	o, err := ports.FindOwner(ctx, port)
	if err != nil || o == nil {
		return nil, err
	}
	var procs []winproc.Process
	if strings.EqualFold(o.Image, pythonImage) {
		list := s.opt.Processes
		if list == nil {
			list = winproc.Processes
		}
		if procs, err = list(); err != nil {
			return nil, err
		}
	}
	root, ok := s.serverRoot(*o, procs)
	if !ok {
		return nil, nil
	}
	s.mu.Lock()
	ours := s.cur != nil && (s.cur.pid == root.PID || s.cur.pid == o.PID)
	s.mu.Unlock()
	if ours {
		return nil, nil
	}
	return &root, nil
}

// KillOrphan kills the orphaned server on port and waits (up to 10 s) for the port to free.
func (s *Supervisor) KillOrphan(ctx context.Context, port int) (*ports.Owner, error) {
	o, err := s.Orphan(ctx, port)
	if err != nil {
		return nil, err
	}
	if o == nil {
		return nil, &Error{Kind: KindNoOrphan, Message: fmt.Sprintf("no orphaned inference server on port %d", port)}
	}
	killPID(o.PID, nil)
	deadline := time.Now().Add(10 * time.Second)
	for !ports.IsFree(port) {
		if time.Now().After(deadline) {
			return o, fmt.Errorf("port %d still in use after killing PID %d", port, o.PID)
		}
		select {
		case <-ctx.Done():
			return o, ctx.Err()
		case <-time.After(100 * time.Millisecond):
		}
	}
	return o, nil
}
