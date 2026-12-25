// Command infer-hub is a local launcher for ninfer-serve with a strict-tools proxy.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"infer-hub/internal/app"
	"infer-hub/internal/autostart"
	"infer-hub/internal/config"
	"infer-hub/internal/failures"
	"infer-hub/internal/proxy"
	"infer-hub/internal/supervisor"
	"infer-hub/internal/ui"
	"infer-hub/internal/winproc"
)

// version is set at build time: -ldflags "-X main.version=…".
var version = "dev"

// shutdownTimeout bounds the cleanup after Ctrl+C / console close (Windows allows ~5 s after
// CTRL_CLOSE_EVENT; killing the server tree normally takes well under a second).
var shutdownTimeout = 4500 * time.Millisecond

func main() {
	args := os.Args[1:]
	if wantsConsole(args) {
		winproc.SetupConsole()
		os.Exit(run(args, os.Stdout, os.Stderr))
	}
	os.Exit(runTray(args))
}

// wantsConsole reports whether args select console mode (SPEC §2.1): --console, and the
// commands that only print (--version, --help, replay).
func wantsConsole(args []string) bool {
	if len(args) > 0 && args[0] == "replay" {
		return true
	}
	for i := 0; i < len(args); i++ {
		a := args[i]
		if a == "--" || len(a) < 2 || a[0] != '-' {
			return false // flag parsing stops here, as in package flag
		}
		name, val, hasVal := strings.Cut(strings.TrimLeft(a, "-"), "=")
		switch name {
		case "console", "version":
			if b, err := strconv.ParseBool(val); !hasVal || (err == nil && b) {
				return true
			}
		case "h", "help":
			return true
		case "ui-port", "config-dir", "start":
			if !hasVal {
				i++ // the next argument is this flag's value, not a flag
			}
		}
	}
	return false
}

type cliOptions struct {
	uiPort    int // -1 = settings.uiPort
	configDir string
	noBrowser bool
	start     string
	version   bool
	console   bool
}

const usage = `usage: infer-hub [--ui-port N] [--config-dir DIR] [--no-browser] [--start PROFILE] [--console]
       infer-hub replay <failure.json|id> [--count N] [--url URL] [--no-strict] [--config-dir DIR]
       infer-hub --version
`

func parseFlags(args []string, stderr io.Writer) (cliOptions, error) {
	var o cliOptions
	fs := flag.NewFlagSet("infer-hub", flag.ContinueOnError)
	fs.SetOutput(stderr)
	fs.Usage = func() {
		fmt.Fprint(stderr, usage)
		fs.PrintDefaults()
	}
	fs.IntVar(&o.uiPort, "ui-port", -1, "web UI port (default: settings uiPort, 8090; 0 = any free port)")
	fs.StringVar(&o.configDir, "config-dir", "", `configuration directory (default: %USERPROFILE%\.config\infer-hub)`)
	fs.BoolVar(&o.noBrowser, "no-browser", false, "do not open the UI in the default browser")
	fs.StringVar(&o.start, "start", "", "start this profile right away")
	fs.BoolVar(&o.version, "version", false, "print the version and exit")
	fs.BoolVar(&o.console, "console", false, "run in a console window instead of the tray")
	if err := fs.Parse(args); err != nil {
		return o, err
	}
	if fs.NArg() > 0 {
		err := fmt.Errorf("unexpected argument %q", fs.Arg(0))
		fmt.Fprintln(stderr, err)
		fs.Usage()
		return o, err
	}
	if o.uiPort < -1 || o.uiPort > 65535 {
		err := fmt.Errorf("invalid --ui-port %d", o.uiPort)
		fmt.Fprintln(stderr, err)
		return o, err
	}
	return o, nil
}

// run parses the command line and returns the process exit code.
func run(args []string, stdout, stderr io.Writer) int {
	if len(args) > 0 && args[0] == "replay" {
		ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
		defer stop()
		return runReplay(ctx, args[1:], stdout, stderr)
	}
	o, err := parseFlags(args, stderr)
	if errors.Is(err, flag.ErrHelp) {
		return 0
	}
	if err != nil {
		return 2
	}
	if o.version {
		fmt.Fprintf(stdout, "infer-hub %s\n", version)
		return 0
	}
	// Ctrl+C, Ctrl+Break and console close (CTRL_CLOSE_EVENT arrives as SIGTERM; Go keeps the
	// process alive until the handler returns or ~5 s pass).
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	return runApp(ctx, o, stdout, stderr, hooks{stopSignals: stop})
}

// hooks are test seams and the tray mode's additions.
type hooks struct {
	serveEnv    []string           // environment for ninfer-serve (tests: the fake server)
	openBrowser func(string) error // default: rundll32 url.dll,FileProtocolHandler
	stopSignals func()             // restores default signal handling (a 2nd Ctrl+C kills at once)
	logDate     bool               // date in the status line timestamps (tray mode log file)
	// onReady runs once the UI listens (tray mode: shows the icon); the returned func runs after
	// the shutdown.
	onReady func(a *app.App, dir, url string, con *console) (cleanup func())
	// beforeInit runs right before App.Init (tests).
	beforeInit func()
}

func openBrowser(url string) error {
	return exec.Command("rundll32", "url.dll,FileProtocolHandler", url).Start()
}

// console prints short timestamped status lines.
type console struct {
	mu       sync.Mutex
	w        io.Writer
	date     bool // tray mode log file: date in the timestamp
	stopping bool
}

func (c *console) printf(format string, a ...any) {
	c.mu.Lock()
	defer c.mu.Unlock()
	layout := "15:04:05"
	if c.date {
		layout = "2006-01-02 15:04:05"
	}
	fmt.Fprintf(c.w, "%s %s\n", time.Now().Format(layout), fmt.Sprintf(format, a...))
}

func (c *console) setStopping() {
	c.mu.Lock()
	c.stopping = true
	c.mu.Unlock()
}

func (c *console) isStopping() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.stopping
}

func (c *console) onEvent(e app.Event) {
	switch d := e.Data.(type) {
	case supervisor.Event:
		switch d.Type {
		case supervisor.EvState:
			if c.isStopping() && d.State == supervisor.Failed {
				return // the server got the same Ctrl+C and exited first
			}
			c.printf("server %s", d.State)
		case supervisor.EvStep:
			if d.Line != "" {
				c.printf("server: %s", d.Line)
			}
		case supervisor.EvStepDown:
			c.printf("not enough GPU memory for %d tokens, retrying with %d", d.StepDown.From, d.StepDown.To)
		case supervisor.EvReady:
			c.printf("server ready on %s, context %d", d.URL, d.Context)
		case supervisor.EvServer:
			if d.Server != nil && d.Server.ToolMarkup != nil {
				c.printf("WARN request #%d: tool call returned as text (%s)", d.Server.ToolMarkup.Req, d.Server.ToolMarkup.Reason)
			}
		}
	case *supervisor.Error:
		c.printf("start failed (%s): %s", d.Kind, firstLine(d.Message))
	case failures.Summary:
		c.printf("tool-failure record saved: %s", d.ID)
	case app.ToolFailure:
		if !d.Replay {
			c.printf("WARN proxy: failed tool call in response #%d", d.ID)
		}
	case proxy.Event:
		if d.Type == proxy.EventStrictRetry {
			if d.Tool != "" {
				c.printf("proxy: the server does not take tool %s as strict (%s), sent without strict", d.Tool, firstLine(d.Message))
			} else {
				c.printf("proxy: strict tool arguments rejected, resent without strict")
			}
		}
	default:
		if e.Source == app.SrcProxy && e.Type == app.EvProxyListen {
			c.printf("proxy for clients: %v", e.Data.(map[string]any)["url"])
		} else if e.Type == app.EvFailureError || e.Type == app.EvUsageError || e.Type == app.EvCleanup {
			c.printf("%v", e.Data.(map[string]any)["message"])
		} else if e.Source == app.SrcProxy && e.Type == app.EvProxyListenErr {
			m := e.Data.(map[string]any)
			c.printf("proxy cannot listen on port %v: %v", m["port"], m["message"])
		}
	}
}

func firstLine(s string) string {
	l, _, _ := strings.Cut(s, "\n")
	return l
}

// autostartCommand is the "Start with Windows" command: this exe, plus --config-dir when dir is
// not the default config dir.
func autostartCommand(dir string) string {
	exe, err := os.Executable()
	if err != nil {
		exe = os.Args[0]
	}
	if def, err := config.ResolveDir(""); err == nil && strings.EqualFold(filepath.Clean(def), filepath.Clean(dir)) {
		dir = ""
	}
	return autostart.Command(exe, dir)
}

// openUIAtStart tells whether a start opens the UI: --no-browser wins, the first run (setup not
// complete) always opens it, otherwise the openUIOnStart setting decides (SPEC §5).
func openUIAtStart(noBrowser, setting, setupReady bool) bool {
	return !noBrowser && (setting || !setupReady)
}

// runApp runs the app until ctx is cancelled, then stops the server and returns the exit code.
func runApp(ctx context.Context, o cliOptions, stdout, stderr io.Writer, h hooks) int {
	dir, err := config.ResolveDir(o.configDir)
	if err != nil {
		fmt.Fprintln(stderr, "infer-hub:", err)
		return 1
	}
	store, err := config.Open(dir)
	if err != nil {
		fmt.Fprintln(stderr, "infer-hub: cannot create the config directory:", err)
		return 1
	}
	lock, err := winproc.AcquireMutex(winproc.MutexName(dir))
	if errors.Is(err, winproc.ErrRunning) {
		return forwardToRunning(dir, o, stderr, h)
	}
	if err != nil {
		fmt.Fprintln(stderr, "infer-hub: single-instance lock:", err)
		return 1
	}
	defer lock.Release()
	// holding the lock, any instance.json is left over from a crash: remove it before the slow
	// Init, so a second start waits for this instance's file instead of reading the old URL
	removeInstance(dir)
	con := &console{w: stdout, date: h.logDate}
	a, err := app.New(app.Options{Store: store, Version: version, ServeEnv: h.serveEnv, OnEvent: con.onEvent,
		Autostart: autostart.Registry{Name: autostart.ValueName}, AutostartCommand: autostartCommand(dir)})
	if err != nil {
		fmt.Fprintln(stderr, "infer-hub:", err)
		return 1
	}
	con.printf("infer-hub %s, config %s", version, dir)
	if h.beforeInit != nil {
		h.beforeInit()
	}
	a.Init(ctx)

	port := o.uiPort
	if port < 0 {
		port = a.Settings().UIPort
	}
	srv := ui.New(a)
	if _, err := srv.Listen(port); err != nil {
		fmt.Fprintf(stderr, "infer-hub: cannot listen on UI port %d (another infer-hub running?): %v\n", port, err)
		a.Shutdown()
		return 1
	}
	go srv.Serve()
	url := srv.URL()
	if err := writeInstance(dir, url); err != nil {
		con.printf("cannot write %s: %v", instanceFile, err)
	}
	defer removeInstance(dir)
	con.printf("UI: %s", url)
	if setup := a.SetupState(); !setup.Ready {
		con.printf("first run: open the UI and set the path to ninfer-serve.exe and the models directory")
	}
	if o.start != "" {
		if e := a.StartServer(o.start); e != nil {
			con.printf("cannot start %q: %s", o.start, e.Message)
		}
	}
	if openUIAtStart(o.noBrowser, a.Settings().OpenUIOnStart, a.SetupState().Ready) {
		open := h.openBrowser
		if open == nil {
			open = openBrowser
		}
		if err := open(url); err != nil {
			con.printf("cannot open the browser: %v", err)
		}
	}

	cleanup := func() {}
	if h.onReady != nil {
		cleanup = h.onReady(a, dir, url, con)
	}
	defer cleanup()

	<-ctx.Done()
	if h.stopSignals != nil {
		h.stopSignals() // a second Ctrl+C terminates immediately
	}
	con.setStopping()
	con.printf("stopping the server and exiting")
	done := make(chan struct{})
	go func() {
		a.Shutdown()
		srv.Close()
		close(done)
	}()
	select {
	case <-done:
		return 0
	case <-time.After(shutdownTimeout):
		fmt.Fprintln(stderr, "infer-hub: shutdown timed out")
		return 1
	}
}

const replayUsage = `usage: infer-hub replay <failure.json|id> [--count N] [--url URL] [--no-strict] [--config-dir DIR]
Resends a stored tool-failure request (not streamed) and reports how often it fails again.
Exit code: 0 no markup, 1 at least one markup, 2 usage or setup error.
`

type replayOptions struct {
	target    string
	count     int
	url       string
	strict    bool
	configDir string
}

// parseReplayFlags accepts the record before, after or between the options.
func parseReplayFlags(args []string, stderr io.Writer) (replayOptions, error) {
	o := replayOptions{strict: true}
	fs := flag.NewFlagSet("infer-hub replay", flag.ContinueOnError)
	fs.SetOutput(stderr)
	fs.Usage = func() {
		fmt.Fprint(stderr, replayUsage)
		fs.PrintDefaults()
	}
	fs.IntVar(&o.count, "count", failures.DefaultReplayCount, "attempts")
	fs.StringVar(&o.url, "url", "", "OpenAI base URL (default: the proxy, http://127.0.0.1:<proxyPort>/v1)")
	noStrict := fs.Bool("no-strict", false, `send every function tool with "strict": false`)
	fs.StringVar(&o.configDir, "config-dir", "", "configuration directory (where ids are looked up)")
	var pos []string
	for {
		if err := fs.Parse(args); err != nil {
			return o, err
		}
		if fs.NArg() == 0 {
			break
		}
		pos = append(pos, fs.Arg(0))
		args = fs.Args()[1:]
	}
	o.strict = !*noStrict
	var err error
	switch {
	case len(pos) == 0:
		err = errors.New("a failure record (file or id) is required")
	case len(pos) > 1:
		err = fmt.Errorf("only one failure record (got %q)", pos)
	case o.count < 1:
		err = fmt.Errorf("invalid --count %d", o.count)
	}
	if err != nil {
		fmt.Fprintln(stderr, err)
		fs.Usage()
		return o, err
	}
	o.target = pos[0]
	return o, nil
}

func runReplay(ctx context.Context, args []string, stdout, stderr io.Writer) int {
	o, err := parseReplayFlags(args, stderr)
	if errors.Is(err, flag.ErrHelp) {
		return 0
	}
	if err != nil {
		return 2
	}
	dir, err := config.ResolveDir(o.configDir)
	if err != nil {
		fmt.Fprintln(stderr, "infer-hub:", err)
		return 2
	}
	store := &config.Store{Dir: dir}
	if o.url == "" {
		port := config.DefaultSettings().ProxyPort
		if st, err := store.Settings(); err == nil {
			port = st.ProxyPort
		}
		o.url = app.ProxyURL(port)
	}
	rec, err := failures.LoadRecord(o.target, store.FailuresDir())
	if err != nil {
		fmt.Fprintln(stderr, "infer-hub:", err)
		return 2
	}
	_, code, err := failures.Replay(ctx, rec, failures.ReplayOptions{Count: o.count, URL: o.url, Strict: o.strict}, stdout)
	if err != nil {
		fmt.Fprintln(stderr, "infer-hub:", err)
	}
	return code
}
