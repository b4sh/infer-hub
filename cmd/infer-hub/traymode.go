package main

import (
	"context"
	"errors"
	"flag"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"infer-hub/internal/app"
	"infer-hub/internal/config"
	"infer-hub/internal/supervisor"
	"infer-hub/internal/tray"
	"infer-hub/internal/ui"
)

const logName = "infer-hub.log"

// lazyLog opens the log file on the first write, so a second instance that only forwards its
// start does not touch the running instance's log.
type lazyLog struct {
	path string
	mu   sync.Mutex
	f    *os.File
	err  error
}

func (l *lazyLog) Write(p []byte) (int, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.f == nil && l.err == nil {
		os.MkdirAll(filepath.Dir(l.path), 0o755)
		l.f, l.err = openLog(l.path, logKeep)
	}
	if l.err != nil {
		return len(p), nil // logging must not fail the app
	}
	return l.f.Write(p)
}

func (l *lazyLog) Close() {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.f != nil {
		l.f.Close()
	}
}

// runTray runs the app without a console: status lines to the log file, a tray icon, fatal
// errors in a message box (SPEC §2.1).
func runTray(args []string) int {
	tray.SetDPIAware()
	errBuf := &syncWriter{}
	o, err := parseFlags(args, errBuf)
	if errors.Is(err, flag.ErrHelp) {
		return 0
	}
	if err != nil {
		tray.MessageBox("infer-hub", errBuf.String(), true)
		return 2
	}
	dir, err := config.ResolveDir(o.configDir)
	if err != nil {
		tray.MessageBox("infer-hub", err.Error(), true)
		return 1
	}
	log := &lazyLog{path: filepath.Join(dir, logName)}
	defer log.Close()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	appDone := make(chan struct{})
	h := hooks{logDate: true, onReady: func(a *app.App, dir, url string, con *console) func() {
		c := &trayCtl{a: a, dir: dir, url: url, logPath: log.path, con: con, quit: cancel, open: openBrowser}
		t, err := tray.New(tray.Options{
			Icon:       ui.FaviconICO(),
			ActiveIcon: ui.FaviconActiveICO(),
			Tooltip:    c.tooltip(),
			Menu:       c.menu,
			OnClick:    func() { c.do(tray.Action{Kind: tray.OpenUI}) },
			Action:     func(act tray.Action) { c.do(act) },
			EndSession: func() {
				con.printf("Windows session ends")
				cancel()
				select { // Windows ends the process when this returns
				case <-appDone:
				case <-time.After(shutdownTimeout + time.Second):
				}
			},
		})
		if err != nil {
			con.printf("cannot show the tray icon: %v", err)
			return func() {}
		}
		c.t = t
		t.SetActive(c.serving())
		stop := c.watch()
		return func() {
			stop()
			t.Close()
			select {
			case <-t.Done():
			case <-time.After(2 * time.Second):
			}
		}
	}}
	code := runApp(ctx, o, log, io.MultiWriter(errBuf, log), h)
	close(appDone)
	if code != 0 && errBuf.String() != "" {
		tray.MessageBox("infer-hub", strings.TrimSpace(errBuf.String()), true)
	}
	return code
}

// syncWriter is a goroutine-safe buffer.
type syncWriter struct {
	mu sync.Mutex
	b  strings.Builder
}

func (s *syncWriter) Write(p []byte) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.b.Write(p)
}
func (s *syncWriter) String() string { s.mu.Lock(); defer s.mu.Unlock(); return s.b.String() }

// trayCtl carries out tray menu commands on the app.
type trayCtl struct {
	a       *app.App
	dir     string
	url     string
	logPath string
	con     *console
	quit    func()
	open    func(string) error
	t       *tray.Tray // nil in tests
}

// running returns the profile whose server is starting or ready.
func running(st supervisor.Status) string {
	if st.Run != nil && (st.State == supervisor.Starting || st.State == supervisor.Ready) {
		return st.Run.ProfileID
	}
	return ""
}

func (c *trayCtl) profiles() []tray.Profile {
	ps, e := c.a.Profiles()
	if e != nil {
		return nil
	}
	out := make([]tray.Profile, len(ps))
	for i, p := range ps {
		out[i] = tray.Profile{ID: p.ID, Name: p.Name, Favorite: p.Favorite}
	}
	return out
}

func (c *trayCtl) menu() []tray.Item {
	return tray.MenuModel(c.profiles(), running(c.a.Status(context.Background(), false).Server))
}

func (c *trayCtl) tooltip() string {
	st := c.a.Status(context.Background(), false).Server
	if st.Run == nil || st.State == supervisor.Stopped {
		return tray.Tooltip("", "")
	}
	name := st.Run.ProfileID
	for _, p := range c.profiles() {
		if p.ID == name && p.Name != "" {
			name = p.Name
		}
	}
	return tray.Tooltip(name, string(st.State))
}

// serving tells whether a model is loaded and served (the tray icon then gets a green dot).
func (c *trayCtl) serving() bool {
	return c.a.Status(context.Background(), false).Server.State == supervisor.Ready
}

// watch keeps the tooltip in step with the server state; the returned func stops it.
func (c *trayCtl) watch() func() {
	ch, unsub := c.a.Subscribe()
	go func() {
		for e := range ch {
			if d, ok := e.Data.(supervisor.Event); ok && d.Type == supervisor.EvState && c.t != nil {
				c.t.SetTooltip(c.tooltip())
				c.t.SetActive(c.serving())
			}
		}
	}()
	return unsub
}

// do runs a menu command.
func (c *trayCtl) do(act tray.Action) {
	var err error
	switch act.Kind {
	case tray.OpenUI:
		err = c.open(c.url)
	case tray.Start:
		var e *app.Error
		if st := c.a.Status(context.Background(), false).Server.State; st == supervisor.Stopped || st == supervisor.Failed {
			e = c.a.StartServer(act.ProfileID)
		} else {
			e = c.a.RestartServer(act.ProfileID) // switch, like Start in the UI
		}
		if e != nil {
			err = errors.New(e.Message)
		}
	case tray.Stop:
		c.a.StopServer()
	case tray.OpenLog:
		err = tray.ShellOpen(c.logPath)
	case tray.OpenConfig:
		err = tray.ShellOpen(c.dir)
	case tray.Quit:
		c.quit()
	}
	if err != nil {
		c.con.printf("tray: %v", err)
		if c.t != nil {
			c.t.Notify("infer-hub", err.Error(), true)
		}
	}
}
