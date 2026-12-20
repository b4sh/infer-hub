package ui

import (
	"context"
	"errors"
	"net"
	"net/http"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"infer-hub/internal/app"
	"infer-hub/internal/config"
	"infer-hub/internal/picker"
)

// Stage 28.2: POST /api/pick with a fake dialog.
func TestPickAPI(t *testing.T) {
	var (
		answer  = func(context.Context) (string, error) { return `C:\x\basalt.exe`, nil }
		got     picker.Request
		opened  = make(chan struct{}, 1)
		release = make(chan struct{})
		closed  = make(chan struct{})
	)
	store, err := config.Open(filepath.Join(t.TempDir(), "cfg"))
	if err != nil {
		t.Fatal(err)
	}
	a, err := app.New(app.Options{Store: store, Pick: func(ctx context.Context, r picker.Request) (string, error) {
		got = r
		return answer(ctx)
	}})
	if err != nil {
		t.Fatal(err)
	}
	s := New(a)
	if _, err := s.Listen(0); err != nil {
		t.Fatal(err)
	}
	go s.Serve()
	defer func() {
		a.Shutdown()
		s.Close()
	}()
	e := &env{base: strings.TrimSuffix(s.URL(), "/"), app: a}
	const body = `{"kind": "basalt", "start": "C:\\x"}`
	pick := func(status int) (res app.PickResult) {
		t.Helper()
		r := e.do(t, "POST", "/api/pick", body)
		want(t, r, status)
		r.json(t, &res)
		return res
	}

	if res := pick(200); res.Path != `C:\x\basalt.exe` || res.Cancelled || got.Kind != picker.Basalt || got.Start != `C:\x` {
		t.Fatalf("%+v %+v", res, got)
	}
	answer = func(context.Context) (string, error) { return "", picker.ErrCancelled }
	if res := pick(200); !res.Cancelled || res.Path != "" {
		t.Fatalf("%+v", res)
	}
	answer = func(context.Context) (string, error) { return "", picker.ErrUnsupported }
	pick(501)
	answer = func(context.Context) (string, error) { return "", errors.New("broken") }
	pick(500)
	want(t, e.do(t, "POST", "/api/pick", `{"kind": "other"}`), 400)
	want(t, e.do(t, "POST", "/api/pick", `{bad`), 400)
	want(t, e.do(t, "POST", "/api/pick", body, "Origin", "http://evil.example"), 403)
	want(t, e.do(t, "POST", "/api/pick", body, "Host", "evil.example"), 403)
	want(t, e.do(t, "POST", "/api/pick", body, "Content-Type", "text/plain"), 415)

	// a second dialog is refused while one is open
	answer = func(context.Context) (string, error) {
		opened <- struct{}{}
		<-release
		return `C:\y`, nil
	}
	first := make(chan int, 1)
	go func() {
		res, err := http.Post(e.base+"/api/pick", "application/json", strings.NewReader(body))
		if err != nil {
			first <- 0
			return
		}
		res.Body.Close()
		first <- res.StatusCode
	}()
	<-opened
	pick(409)
	close(release)
	if st := <-first; st != 200 {
		t.Fatalf("first dialog: %d", st)
	}

	// a closed page closes the dialog
	answer = func(ctx context.Context) (string, error) {
		opened <- struct{}{}
		<-ctx.Done()
		close(closed)
		return "", picker.ErrCancelled
	}
	ctx, cancel := context.WithCancel(context.Background())
	go func() {
		req, _ := http.NewRequestWithContext(ctx, "POST", e.base+"/api/pick", strings.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		if res, err := http.DefaultClient.Do(req); err == nil {
			res.Body.Close()
		}
	}()
	<-opened
	cancel()
	select {
	case <-closed:
	case <-time.After(10 * time.Second):
		t.Fatal("the dialog stays open after the page is gone")
	}
}

func TestChatWhileProxyOff(t *testing.T) {
	e := newEnv(t, true)
	want(t, e.do(t, "PUT", "/api/settings", `{"autostartProxy": false}`), 200)
	r := e.do(t, "POST", "/api/chat", `{}`)
	want(t, r, 503)
	if !strings.Contains(string(r.body), "proxy is off") {
		t.Fatalf("%s", r.body)
	}
}

// When the proxy could not listen (its port held by another program), the Chat tab gets a clear
// error instead of talking to that program (review 2.10).
func TestChatWhileProxyNotListening(t *testing.T) {
	e := newEnv(t, true)
	want(t, e.do(t, "PUT", "/api/settings", `{"autostartProxy": false}`), 200)
	port := e.app.Settings().ProxyPort
	ln, err := net.Listen("tcp", net.JoinHostPort("127.0.0.1", strconv.Itoa(port)))
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	want(t, e.do(t, "PUT", "/api/settings", `{"autostartProxy": true}`), 200)
	if px := e.app.Status(context.Background(), false).Proxy; px.Listening || px.Error == "" {
		t.Fatalf("%+v", px)
	}
	r := e.do(t, "POST", "/api/chat", `{}`)
	want(t, r, 503)
	if !strings.Contains(string(r.body), "not listening on port "+strconv.Itoa(port)) {
		t.Fatalf("%s", r.body)
	}
}

// Stage 28.4: the dialog's sections and fields.
func TestPageSettingsLayout(t *testing.T) {
	e := newEnv(t, false)
	page := string(e.do(t, "GET", "/", "").body)
	dlg := page[strings.Index(page, `<dialog id="setup-card">`):]
	dlg = dlg[:strings.Index(dlg, "</dialog>")]
	at := 0
	for _, s := range []string{"<h3>Models</h3>", `id="s-models"`, `data-pick="models"`, `id="s-models-check"`,
		"<h3>Engines</h3>", `id="s-serve"`, `data-pick="ninfer"`, `id="s-serve-check"`,
		`id="s-basalt"`, `data-pick="basalt"`, `id="s-basalt-check"`,
		`id="s-python"`, "<h3>Python environment", `id="s-basalt-python"`, `data-pick="python"`, `id="btn-py-prepare"`,
		"<h3>Startup</h3>", `id="s-start-windows" type="checkbox"`, `id="s-start-windows-hint"`, `id="s-open-ui" type="checkbox"`, // Stage 35
		`<details id="s-adv" class="set-adv">`, // collapsed
		`id="s-autostart"`, `id="s-proxy-port"`, `id="s-server-port"`, `id="s-ui-port"`, `id="s-timeout"`, `id="s-keep"`,
		`id="s-error"`, `id="btn-settings-save"`} {
		i := strings.Index(dlg[at:], s)
		if i < 0 {
			t.Fatalf("no %q after offset %d of the dialog", s, at)
		}
		at += i + len(s)
	}
	if n := strings.Count(dlg, "data-pick="); n != 5 { // Stage 36.7: llama-server.exe
		t.Fatalf("%d Browse buttons, want 5", n)
	}
	js := string(e.do(t, "GET", "/app.js", "").body)
	for _, s := range []string{`api("POST", "/api/pick"`, "ChatLib.invalidSettings(", "ChatLib.proxyOff(", `$("s-adv").open = false`, `"proxy off"`,
		"ChatLib.startWithWindowsHint(", `openUIOnStart: $("s-open-ui").checked`, `...startupField.patch($("s-start-windows").checked)`, "startupField.loaded(seq)", "startupField.touched()"} {
		if !strings.Contains(js, s) {
			t.Fatalf("app.js has no %q", s)
		}
	}
}
