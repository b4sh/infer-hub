package ui

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"testing"
	"time"

	"infer-hub/internal/app"
	"infer-hub/internal/config"
	"infer-hub/internal/failures"
	"infer-hub/internal/gpu"
	"infer-hub/internal/memopts/memtest"
	"infer-hub/internal/proxy"
	"infer-hub/internal/testsrv"
)

func TestMain(m *testing.M) {
	testsrv.MaybeRun()
	os.Exit(m.Run())
}

type env struct {
	base string // http://127.0.0.1:port
	port int
	app  *app.App
}

func newEnv(t *testing.T, ready bool, fake ...string) *env {
	t.Helper()
	dir := t.TempDir()
	models := filepath.Join(dir, "models")
	os.MkdirAll(models, 0o755)
	os.WriteFile(filepath.Join(models, "m.ninfer"), []byte("x"), 0o644)
	store, err := config.Open(filepath.Join(dir, "cfg"))
	if err != nil {
		t.Fatal(err)
	}
	st := config.DefaultSettings()
	st.ProxyPort, st.ServerPort = testsrv.FreePort(t), testsrv.FreePort(t)
	st.StartupTimeoutSec = 10
	if ready {
		st.NinferServe, st.ModelsDir = testsrv.Exe(), models
	}
	if err := store.SaveSettings(st); err != nil {
		t.Fatal(err)
	}
	a, err := app.New(app.Options{Store: store, Version: "test", ServeEnv: testsrv.Env(fake...), KillGrace: 300 * time.Millisecond,
		GPUs: func(context.Context) ([]gpu.GPU, error) {
			p, l := 150.0, 300.0
			return []gpu.GPU{{Name: "Fake GPU", TotalMiB: 16000, PowerW: &p, PowerLimitW: &l}}, nil
		}})
	if err != nil {
		t.Fatal(err)
	}
	a.Init(context.Background())
	s := New(a)
	port, err := s.Listen(0)
	if err != nil {
		t.Fatal(err)
	}
	go s.Serve()
	t.Cleanup(func() {
		a.Shutdown()
		s.Close()
	})
	if s.URL() != "http://127.0.0.1:"+strconv.Itoa(port)+"/" {
		t.Fatal(s.URL())
	}
	return &env{base: "http://127.0.0.1:" + strconv.Itoa(port), port: port, app: a}
}

type resp struct {
	status int
	header http.Header
	body   []byte
}

func (r resp) json(t *testing.T, v any) {
	t.Helper()
	if err := json.Unmarshal(r.body, v); err != nil {
		t.Fatalf("%v: %s", err, r.body)
	}
}

func (e *env) do(t *testing.T, method, path, body string, hdr ...string) resp {
	t.Helper()
	req, err := http.NewRequest(method, e.base+path, strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	if body != "" {
		req.Header.Set("Content-Type", "application/json")
	}
	for i := 0; i+1 < len(hdr); i += 2 {
		if strings.EqualFold(hdr[i], "host") {
			req.Host = hdr[i+1]
		} else {
			req.Header.Set(hdr[i], hdr[i+1])
		}
	}
	res, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer res.Body.Close()
	b, _ := io.ReadAll(res.Body)
	return resp{res.StatusCode, res.Header, b}
}

func want(t *testing.T, r resp, status int) {
	t.Helper()
	if r.status != status {
		t.Fatalf("status %d, want %d: %s", r.status, status, r.body)
	}
}

func TestStaticFilesEmbedded(t *testing.T) {
	e := newEnv(t, false)
	r := e.do(t, "GET", "/", "")
	want(t, r, 200)
	if !strings.Contains(string(r.body), `<script src="app.js">`) || !strings.HasPrefix(r.header.Get("Content-Type"), "text/html") {
		t.Fatalf("%s", r.body[:100])
	}
	if !strings.Contains(r.header.Get("Content-Security-Policy"), "default-src 'self'") || r.header.Get("X-Frame-Options") != "DENY" {
		t.Fatal(r.header)
	}
	for file, ct := range map[string]string{"/app.js": "javascript", "/style.css": "text/css"} {
		r := e.do(t, "GET", file, "")
		want(t, r, 200)
		if !strings.Contains(r.header.Get("Content-Type"), ct) || len(r.body) < 1000 {
			t.Fatalf("%s: %s", file, r.header.Get("Content-Type"))
		}
	}
	want(t, e.do(t, "GET", "/nope.js", ""), 404)
	want(t, e.do(t, "GET", "/api/nope", ""), 404)
	want(t, e.do(t, "POST", "/", "{}"), 405)
}

func TestHostAndOriginChecks(t *testing.T) {
	e := newEnv(t, false)
	want(t, e.do(t, "GET", "/api/status", "", "Host", "evil.example:"+strconv.Itoa(e.port)), 403)
	want(t, e.do(t, "GET", "/", "", "Host", "127.0.0.1:1"), 403)
	want(t, e.do(t, "GET", "/api/status", "", "Host", "localhost:"+strconv.Itoa(e.port)), 200)
	want(t, e.do(t, "POST", "/api/server/stop", "{}", "Origin", "http://evil.example"), 403)
	want(t, e.do(t, "POST", "/api/server/stop", "{}", "Origin", "http://localhost:"+strconv.Itoa(e.port)), 200)
	// a cross-site form can only send text/plain etc.
	want(t, e.do(t, "POST", "/api/server/stop", "{}", "Content-Type", "text/plain"), 415)
	want(t, e.do(t, "PUT", "/api/settings", "{}", "Content-Type", "application/x-www-form-urlencoded"), 415)
	want(t, e.do(t, "POST", "/api/server/stop", "{}", "Content-Type", "application/json; charset=utf-8"), 200)
	want(t, e.do(t, "POST", "/api/preview", `{"id":"`+strings.Repeat("a", maxBody)+`"}`), 413)
	want(t, e.do(t, "POST", "/api/preview", `{bad`), 400)
}

func TestFirstRunGating(t *testing.T) {
	e := newEnv(t, false)
	var st app.Status
	e.do(t, "GET", "/api/status", "").json(t, &st)
	if st.Setup.Ready || st.Version != "test" || st.ConfigDir == "" {
		t.Fatalf("%+v", st)
	}
	if runtime.GOOS == "windows" && (st.Host == nil || st.Host.TotalMiB <= 0 || st.Host.AvailMiB <= 0) {
		t.Fatalf("host %+v", st.Host) // Stage 25.4: host RAM without a server
	}
	r := e.do(t, "POST", "/api/server/start", `{"profileId":"x"}`)
	want(t, r, 409)
	var er struct{ Error, Kind string }
	r.json(t, &er)
	if er.Kind != app.KindSetup || er.Error == "" {
		t.Fatalf("%s", r.body)
	}
	want(t, e.do(t, "GET", "/api/models", ""), 409)
	want(t, e.do(t, "POST", "/api/models/rescan", "{}"), 409)

	// invalid path -> 400 with a message; valid paths -> ready
	r = e.do(t, "PUT", "/api/settings", `{"ninferServe":"C:\\no\\ninfer-serve.exe"}`)
	want(t, r, 400)
	body, _ := json.Marshal(map[string]any{"ninferServe": testsrv.Exe(), "modelsDir": filepath.Join(filepath.Dir(st.ConfigDir), "models")})
	r = e.do(t, "PUT", "/api/settings", string(body))
	want(t, r, 200)
	var sr app.SettingsResult
	r.json(t, &sr)
	if !sr.Setup.Ready || len(sr.Created) != 1 {
		t.Fatalf("%s", r.body)
	}
	var gs app.SettingsResult
	e.do(t, "GET", "/api/settings", "").json(t, &gs)
	if !gs.Setup.Ready || gs.Settings.NinferServe != testsrv.Exe() {
		t.Fatalf("%+v", gs)
	}
	var mr app.ModelsResult
	e.do(t, "GET", "/api/models", "").json(t, &mr)
	if ms := mr.Models; len(ms) != 1 || ms[0].Profiles[0] != "m-default" || mr.Tables == nil {
		t.Fatalf("%+v", mr)
	}
}

func TestProfilesAPI(t *testing.T) {
	e := newEnv(t, true)
	want(t, e.do(t, "POST", "/api/profiles", `{"id":"p1","model":"m.ninfer","options":{"max-context":32768}}`), 201)
	want(t, e.do(t, "POST", "/api/profiles", `{"id":"p1","model":"m.ninfer"}`), 409)
	var p app.ProfileView // Profile's UnmarshalJSON is promoted: ModelExists is checked in the raw body
	r := e.do(t, "GET", "/api/profiles/p1", "")
	r.json(t, &p)
	if !strings.Contains(string(r.body), `"modelExists":true`) || p.Source != config.SourceUser || p.Options["max-context"] != json.Number("32768") || !p.StrictTools.Enabled {
		t.Fatalf("%+v", p)
	}
	want(t, e.do(t, "GET", "/api/profiles/nope", ""), 404)
	want(t, e.do(t, "PUT", "/api/profiles/p1", `{"id":"p2","model":"m.ninfer"}`), 400)
	r = e.do(t, "PUT", "/api/profiles/p1", `{"model":"m.ninfer","options":{"--Port":1}}`)
	want(t, r, 400)
	if !strings.Contains(string(r.body), "problems") {
		t.Fatalf("%s", r.body)
	}
	// the view's extra fields are accepted back (the UI sends what it got)
	p.Name = "Renamed"
	b, _ := json.Marshal(p)
	want(t, e.do(t, "PUT", "/api/profiles/p1", string(b)), 200)
	var ps []app.ProfileView
	e.do(t, "GET", "/api/profiles", "").json(t, &ps)
	if len(ps) != 2 {
		t.Fatalf("%+v", ps)
	}
	var pv app.Preview
	e.do(t, "POST", "/api/preview", string(b)).json(t, &pv)
	if !pv.OK || !strings.Contains(pv.Ini, "max-context = 32768") {
		t.Fatalf("%+v", pv)
	}
	// favorite: own endpoint, only that field changes
	r = e.do(t, "PUT", "/api/profiles/p1/favorite", `{"favorite":true}`)
	want(t, r, 200)
	if !strings.Contains(string(r.body), `"favorite":true`) || !strings.Contains(string(r.body), `"name":"Renamed"`) {
		t.Fatalf("%s", r.body)
	}
	want(t, e.do(t, "PUT", "/api/profiles/nope/favorite", `{"favorite":true}`), 404)
	want(t, e.do(t, "PUT", "/api/profiles/p1/favorite", `{}`), 400)
	want(t, e.do(t, "PUT", "/api/profiles/p1/favorite", `{"favorite":"yes"}`), 400)
	want(t, e.do(t, "PUT", "/api/profiles/p1/favorite", `{"favorite":false}`, "Content-Type", "text/plain"), 415)
	e.do(t, "GET", "/api/profiles/p1", "").json(t, &p)
	if !p.Favorite {
		t.Fatal("favorite not stored (or the 415 request changed it)")
	}
	want(t, e.do(t, "DELETE", "/api/profiles/p1", ""), 200)
	want(t, e.do(t, "DELETE", "/api/profiles/p1", ""), 404)
	var rs app.RescanResult
	e.do(t, "POST", "/api/models/rescan", "{}").json(t, &rs)
	if len(rs.Models) != 1 || len(rs.Created) != 0 {
		t.Fatalf("%+v", rs)
	}
}

// sse reads events from /api/events.
type sse struct {
	res *http.Response
	ch  chan app.Event
	raw chan string
}

func openSSE(t *testing.T, e *env) *sse {
	t.Helper()
	res, err := http.Get(e.base + "/api/events")
	if err != nil {
		t.Fatal(err)
	}
	if ct := res.Header.Get("Content-Type"); ct != "text/event-stream" {
		t.Fatal(ct)
	}
	s := &sse{res: res, ch: make(chan app.Event, 1000), raw: make(chan string, 1000)}
	go func() {
		defer close(s.ch)
		sc := bufio.NewScanner(res.Body)
		sc.Buffer(make([]byte, 1<<20), 1<<20)
		for sc.Scan() {
			line := sc.Text()
			if strings.HasPrefix(line, ":") {
				s.raw <- line
			}
			data, ok := strings.CutPrefix(line, "data: ")
			if !ok {
				continue
			}
			var ev app.Event
			if json.Unmarshal([]byte(data), &ev) == nil {
				s.ch <- ev
			}
		}
	}()
	t.Cleanup(func() { res.Body.Close() })
	return s
}

func (s *sse) waitType(t *testing.T, src, typ string) app.Event {
	t.Helper()
	timeout := time.After(10 * time.Second)
	for {
		select {
		case ev, ok := <-s.ch:
			if !ok {
				t.Fatalf("stream closed before %s/%s", src, typ)
			}
			if ev.Source == src && ev.Type == typ {
				return ev
			}
		case <-timeout:
			t.Fatalf("timeout waiting for %s/%s", src, typ)
		}
	}
}

func TestServerLifecycleWithSSE(t *testing.T) {
	old := PingInterval
	PingInterval = 50 * time.Millisecond
	defer func() { PingInterval = old }()
	e := newEnv(t, true)
	s := openSSE(t, e)
	hello := s.waitType(t, "ui", "hello")
	if hello.Data.(map[string]any)["version"] != "test" {
		t.Fatalf("%+v", hello)
	}
	r := e.do(t, "POST", "/api/server/start", `{"profileId":"m-default"}`)
	want(t, r, 202)
	want(t, e.do(t, "POST", "/api/server/start", `{"profileId":"m-default"}`), 409)
	s.waitType(t, "server", "log")
	ready := s.waitType(t, "server", "ready")
	if ready.Data.(map[string]any)["context"] != float64(16384) {
		t.Fatalf("%+v", ready)
	}
	var st app.Status
	e.do(t, "GET", "/api/status", "").json(t, &st)
	if st.Server.State != "ready" || st.Server.Run.ProfileID != "m-default" || !st.Proxy.Listening {
		t.Fatalf("%+v", st.Server)
	}
	var logs []string
	e.do(t, "GET", "/api/logs?n=5", "").json(t, &logs)
	if len(logs) == 0 || len(logs) > 5 {
		t.Fatalf("%v", logs)
	}
	select {
	case <-s.raw:
	case <-time.After(5 * time.Second):
		t.Fatal("no ping")
	}
	want(t, e.do(t, "POST", "/api/server/kill-orphan", "{}"), 409)
	want(t, e.do(t, "POST", "/api/server/restart", `{}`), 202)
	s.waitType(t, "server", "ready")
	want(t, e.do(t, "POST", "/api/server/stop", ""), 415) // an empty cross-site POST must not stop it
	r = e.do(t, "POST", "/api/server/stop", "{}")
	want(t, r, 200)
	r.json(t, &st)
	if st.Server.State != "stopped" {
		t.Fatalf("%s", r.body)
	}
	want(t, e.do(t, "POST", "/api/server/kill-orphan", "{}"), 404)

	// Shutdown closes the event stream
	e.app.Shutdown()
	timeout := time.After(5 * time.Second)
	for {
		select {
		case _, ok := <-s.ch:
			if !ok {
				return
			}
		case <-timeout:
			t.Fatal("stream not closed on shutdown")
		}
	}
}

func TestFailuresAPI(t *testing.T) {
	e := newEnv(t, true)
	var l []failures.Summary
	r := e.do(t, "GET", "/api/failures", "")
	want(t, r, 200)
	if r.json(t, &l); len(l) != 0 {
		t.Fatal(string(r.body))
	}
	dir := filepath.Join(e.app.Status(context.Background(), false).ConfigDir, "failures")
	rec := failures.Build(&proxy.Capture{EndedAt: time.Now(), SentBody: []byte(`{"messages":[]}`), Status: 200,
		ContentType: "application/json", Response: []byte(`{"choices":[{"message":{"content":"` + proxy.Marker + `{\"name\":\"shell\"}"}}]}`)},
		failures.Context{ProxyID: 3, ProfileID: "m-default"})
	if err := failures.NewStore(dir, 50).Save(rec); err != nil {
		t.Fatal(err)
	}
	r = e.do(t, "GET", "/api/failures", "")
	if r.json(t, &l); len(l) != 1 || l[0].ID != rec.ID || *l[0].ToolName != "shell" {
		t.Fatal(string(r.body))
	}
	r = e.do(t, "GET", "/api/failures/"+rec.ID, "")
	want(t, r, 200)
	var got failures.Record
	if r.json(t, &got); got.ID != rec.ID || got.ProfileID != "m-default" || !strings.HasPrefix(r.header.Get("Content-Type"), "application/json") {
		t.Fatal(string(r.body))
	}
	var c map[string]string
	r = e.do(t, "GET", "/api/failures/"+rec.ID+"/replay-command", "")
	want(t, r, 200)
	if r.json(t, &c); !strings.Contains(c["command"], " replay ") || !strings.Contains(c["command"], rec.ID+".json") {
		t.Fatal(c)
	}
	want(t, e.do(t, "GET", "/api/failures/..%5Csettings", ""), 404)
	want(t, e.do(t, "GET", "/api/failures/nope/replay-command", ""), 404)
	want(t, e.do(t, "DELETE", "/api/failures/"+rec.ID, "", "Origin", "http://evil.example"), 403)
	want(t, e.do(t, "DELETE", "/api/failures/"+rec.ID, ""), 200)
	want(t, e.do(t, "DELETE", "/api/failures/"+rec.ID, ""), 404)
}

func TestTunerAPI(t *testing.T) {
	e := newEnv(t, true, "FAKE_FIT_CONTEXT=30000", "FAKE_CTX_TRAIN=65536", "FAKE_DELAY_MS=10")
	var gs []gpu.GPU
	r := e.do(t, "GET", "/api/gpu", "")
	want(t, r, 200)
	if r.json(t, &gs); len(gs) != 1 || gs[0].Name != "Fake GPU" || !strings.Contains(string(r.body), `"powerW":150,"powerLimitW":300`) {
		t.Fatal(string(r.body))
	}
	var st app.TunerState
	r = e.do(t, "GET", "/api/tuner", "")
	want(t, r, 200)
	if r.json(t, &st); st.Running || st.Result != nil || st.Probes == nil {
		t.Fatal(string(r.body))
	}
	want(t, e.do(t, "POST", "/api/tuner/save", `{"id":"x"}`), 409)
	want(t, e.do(t, "POST", "/api/tuner/start", `{"profileId":"m-default","granularity":1}`), 400)
	want(t, e.do(t, "POST", "/api/tuner/start", `{"profileId":"m-default"}`, "Content-Type", "text/plain"), 415)
	r = e.do(t, "POST", "/api/tuner/start", `{"profileId":"m-default","target":"max-context","marginSteps":0,"bench":{"enabled":false}}`)
	want(t, r, 202)
	deadline := time.Now().Add(20 * time.Second)
	for {
		r = e.do(t, "GET", "/api/tuner", "")
		st = app.TunerState{}
		if r.json(t, &st); !st.Running {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("tuner did not finish")
		}
		time.Sleep(50 * time.Millisecond)
	}
	if st.Phase != "done" || st.Result == nil || st.Result.MaxContext != 24576 || st.Result.RecommendedContext != 24576 ||
		st.Result.Spec != "none" || st.Result.Cap != 65536 {
		t.Fatal(string(r.body))
	}
	want(t, e.do(t, "POST", "/api/tuner/save", `{"id":""}`), 400)
	r = e.do(t, "POST", "/api/tuner/save", `{"id":"m-max","name":"M max"}`)
	want(t, r, 201)
	var p app.ProfileView
	if r.json(t, &p); p.ID != "m-max" || p.Source != config.SourceTuner || p.Measured == nil || p.Measured.MaxContext != 24576 {
		t.Fatal(string(r.body))
	}
	r = e.do(t, "POST", "/api/tuner/cancel", "{}")
	want(t, r, 200)
	if r.json(t, &st); st.Saved != "m-max" {
		t.Fatal(string(r.body))
	}
}

func TestOptionsCatalogAPI(t *testing.T) {
	e := newEnv(t, true)
	var c app.OptionsCatalog
	r := e.do(t, "GET", "/api/options/catalog?model=Inkling-2-Mini-GSQ-RCO-IQ3_S-ninfer-v3.ninfer", "")
	want(t, r, 200)
	r.json(t, &c)
	if c.Family != "inkling2" || len(c.Entries) == 0 {
		t.Fatalf("%+v", c)
	}
	found := false
	for _, x := range c.Entries {
		if x.Key == "kv-dtype" {
			found = true
			if x.Values[0] != "mxfp8" || !x.Lossy {
				t.Fatalf("%+v", x)
			}
		}
	}
	if !found {
		t.Fatal("no kv-dtype")
	}
	e.do(t, "GET", "/api/options/catalog", "").json(t, &c)
	if c.Family != "" || len(c.Entries) == 0 {
		t.Fatalf("%+v", c)
	}
	// Stage 19.3: the family comes from the model file's manifest, not its name
	os.WriteFile(filepath.Join(e.app.Settings().ModelsDir, "Caveling-2-Mini.ninfer"), testsrv.ModelFile("inkling2"), 0o644)
	e.do(t, "GET", "/api/options/catalog?model=Caveling-2-Mini.ninfer", "").json(t, &c)
	if c.Family != "inkling2" {
		t.Fatalf("%+v", c)
	}
	// profile save with a value outside the catalog -> saved, with a warning (§3.6)
	r = e.do(t, "POST", "/api/profiles", `{"id":"p1","model":"m.ninfer","options":{"kv-dtype":"fp4"}}`)
	want(t, r, 201)
	if !strings.Contains(string(r.body), `"warnings":["kv-dtype must be one of`) {
		t.Fatalf("%s", r.body)
	}
}

// Stage 20.4: the models endpoint lists the n-gram tables apart from the models, each with the
// models it matches; the catalog of a Qwen4 model has the flashnext family and its fields.
func TestModelsAPITablesAndFlashNext(t *testing.T) {
	e := newEnv(t, true)
	dir := e.app.Settings().ModelsDir
	memtest.Write(t, dir, "Qwen4-35B.ninfer", memtest.Qwen4Model(248320, 3, 8, false))
	memtest.Write(t, dir, "Qwen4-bound.ninfer", memtest.Qwen4Model(248320, 3, 8, true))
	memtest.Write(t, dir, "Qwen4-ngram-table.ninfer", memtest.NgramTable(248320, 3, 8))
	memtest.Write(t, dir, "Other-table.ninfer", memtest.NgramTable(1000, 2, 4))
	var rs app.RescanResult
	e.do(t, "POST", "/api/models/rescan", "{}").json(t, &rs)
	if len(rs.Models) != 3 || len(rs.Tables) != 2 {
		t.Fatalf("%+v", rs)
	}
	var mr app.ModelsResult
	r := e.do(t, "GET", "/api/models", "")
	want(t, r, 200)
	r.json(t, &mr)
	files := []string{}
	for _, m := range mr.Models {
		files = append(files, m.File)
	}
	if strings.Join(files, ",") != "m.ninfer,Qwen4-35B.ninfer,Qwen4-bound.ninfer" {
		t.Fatalf("models %v", files)
	}
	if len(mr.Tables) != 2 || mr.Tables[0].File != "Other-table.ninfer" || len(mr.Tables[0].Models) != 0 ||
		mr.Tables[1].File != "Qwen4-ngram-table.ninfer" || strings.Join(mr.Tables[1].Models, ",") != "Qwen4-35B.ninfer,Qwen4-bound.ninfer" ||
		mr.Tables[1].Size == 0 {
		t.Fatalf("tables %+v", mr.Tables)
	}
	if !strings.Contains(string(r.body), `"models":[]`) {
		t.Fatalf("a table with no models must list [] (%s)", r.body)
	}
	var c app.OptionsCatalog
	e.do(t, "GET", "/api/options/catalog?model=Qwen4-35B.ninfer", "").json(t, &c)
	keys := map[string]bool{}
	for _, x := range c.Entries {
		keys[x.Key] = true
	}
	if c.Family != "flashnext" {
		t.Fatalf("%+v", c)
	}
	for _, k := range []string{"ngram-table", "ngram-residency", "ngram-ram-mib", "kv-resident", "expert-cache-mib", "draft-tokens", "cuda-graph"} {
		if !keys[k] {
			t.Fatalf("no %s in %v", k, keys)
		}
	}
	e.do(t, "GET", "/api/options/catalog?model=m.ninfer", "").json(t, &c)
	for _, x := range c.Entries {
		if strings.HasPrefix(x.Key, "ngram-") || x.Key == "kv-resident" {
			t.Fatalf("%s offered for a non-flashnext model", x.Key)
		}
	}
	lib := string(e.do(t, "GET", "/chatlib.js", "").body) // family labels live in ChatLib (Stage 21.9)
	if !strings.Contains(lib, `flashnext: "Qwen4 / Flash-Next"`) {
		t.Fatal("chatlib.js has no flashnext family label")
	}
}

func TestPageHasMemorySection(t *testing.T) {
	e := newEnv(t, false)
	r := e.do(t, "GET", "/", "")
	for _, s := range []string{`id="mem-options"`, "Server options"} {
		if !strings.Contains(string(r.body), s) {
			t.Fatalf("index.html has no %q", s)
		}
	}
	js := string(e.do(t, "GET", "/app.js", "").body)
	for _, s := range []string{"/api/options/catalog", "function renderFields", `field.value = ""; clearUnmet(e.key); changed()`} {
		if !strings.Contains(js, s) {
			t.Fatalf("app.js has no %q", s)
		}
	}
}

// New models found by Rescan or a settings save are reported once, by the new-models banner
// (§3.1): the Rescan and Save banners do not list them again.
func TestNewModelsReportedOnce(t *testing.T) {
	e := newEnv(t, false)
	js := string(e.do(t, "GET", "/app.js", "").body)
	for _, s := range []string{"New models found; default profiles created", "Saved. Default profiles created"} {
		if strings.Contains(js, s) {
			t.Fatalf("app.js still has %q", s)
		}
	}
	if !strings.Contains(js, "ChatLib.rescanMessage(r)") {
		t.Fatal("rescan does not use ChatLib.rescanMessage")
	}
}

// Stage 18 (§5.1): the editor shows only the VRAM-saving options (+ Custom options);
// the removed fields are gone, and the catalog serves the new entries to the page.
func TestEditorVRAMSavingFields(t *testing.T) {
	e := newEnv(t, false)
	page := string(e.do(t, "GET", "/", "").body)
	for _, s := range []string{`id="f-model"`, `id="f-max-context"`, `data-ctx="262144"`, `id="spec-seg"`,
		`id="f-vision"`, `id="mem-options"`, `id="behavior-options"`, `id="free-options"`, "Server options"} {
		if !strings.Contains(page, s) {
			t.Fatalf("index.html has no %q", s)
		}
	}
	// the editor's sections start collapsed (§5.1)
	if strings.Contains(page, "<details open") {
		t.Fatal("a section is open by default")
	}
	if !strings.Contains(page, `<details id="server-options-card">`) {
		t.Fatal("no collapsed Server options section")
	}
	for _, s := range []string{`id="f-max-concurrency"`, `id="f-prefill-chunk"`, `id="f-default-max-tokens"`,
		`id="f-vision-max-merged"`, `<label for="f-max-concurrency">`, "More options", "Memory / context"} {
		if strings.Contains(page, s) {
			t.Fatalf("index.html still has %q", s)
		}
	}
	// the fields come from the catalog (Stage 40); chatlib.js has the basic ones only
	js := string(e.do(t, "GET", "/app.js", "").body)
	lib := string(e.do(t, "GET", "/chatlib.js", "").body)
	for _, s := range []string{
		`["max-context", "vision"]`, `(e) => e.section`,
	} {
		if !strings.Contains(lib, s) {
			t.Fatalf("chatlib.js has no %q", s)
		}
	}
	if !strings.Contains(js, "ChatLib.splitOptions(o, ChatLib.fieldKeys(S.catalog.entries, draftEngine()))") {
		t.Fatal("app.js does not split the options by the catalog's field keys")
	}
	for _, s := range []string{"f-max-concurrency", "f-prefill-chunk", "f-default-max-tokens", "f-vision-max-merged"} {
		if strings.Contains(js, s) {
			t.Fatalf("app.js still uses %q", s)
		}
	}
	var c struct {
		Entries []struct {
			Key     string `json:"key"`
			Section string `json:"section"`
			Group   string `json:"group"`
			Needs   string `json:"needs"`
		} `json:"entries"`
	}
	e.do(t, "GET", "/api/options/catalog?model=Inkling-2-Mini-GSQ-RCO-IQ3_S-ninfer-v3.ninfer", "").json(t, &c)
	have := map[string]bool{}
	for _, x := range c.Entries {
		have[x.Key] = true
		if x.Key == "expert-cache-mib" && (x.Section != "server" || x.Group != "Weights" || x.Needs != "moe") {
			t.Fatalf("%+v", x)
		}
	}
	for _, k := range []string{"kv-dtype", "expert-residency", "expert-host-mib", "expert-route-bias", "host-cache-mib", "default-reasoning-effort", "reasoning-loop"} {
		if !have[k] {
			t.Fatalf("catalog has no %s", k)
		}
	}
}

func TestMetricsAPI(t *testing.T) {
	e := newEnv(t, true, "FAKE_REQUESTS=2")
	var m app.Metrics
	r := e.do(t, "GET", "/api/metrics", "")
	want(t, r, 200)
	r.json(t, &m)
	if len(m.Requests) != 0 || len(m.VRAM) != 0 {
		t.Fatalf("%s", r.body)
	}
	s := openSSE(t, e)
	want(t, e.do(t, "POST", "/api/server/start", `{"profileId":"m-default"}`), 202)
	s.waitType(t, "app", "metric")
	deadline := time.Now().Add(10 * time.Second)
	for {
		e.do(t, "GET", "/api/metrics", "").json(t, &m)
		if len(m.Requests) == 2 && len(m.VRAM) >= 1 {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("%+v", m)
		}
		time.Sleep(20 * time.Millisecond)
	}
	if m.Requests[1].Req != 2 || m.Requests[1].DecodeTokS != 120 || m.VRAM[0].TotalMiB != 16000 {
		t.Fatalf("%+v", m)
	}
}

func TestPageLayout(t *testing.T) {
	e := newEnv(t, false)
	page := string(e.do(t, "GET", "/", "").body)
	for _, s := range []string{
		`id="tab-btn-profiles"`, `id="tab-btn-monitor"`, `id="tab-profiles"`, `id="tab-monitor"`, // tabs
		`<dialog id="setup-card">`, `id="btn-theme"`, // settings dialog, theme toggle
		`id="profile-list"`, `id="f-max-context"`, `data-ctx="262144"`, `id="spec-seg"`, `id="f-sd-enabled"`, // basic view
		`id="adv-toggle"`, `id="adv"`, `id="mem-options"`, `id="free-options"`, `id="preview-ini"`, `id="preview-cmd"`, // Advanced
		`id="tuner-card"`, `id="models-card"`,
		`id="stats"`, `id="failures-card"`, `id="failures"`, // Monitor: tiles, failed tool calls
		`id="log"`, `id="log-filter"`, `id="log-search"`, `id="log-follow"`, `id="log-clear"`, // Monitor: log
	} {
		if !strings.Contains(page, s) {
			t.Fatalf("index.html has no %q", s)
		}
	}
	// the command line and launch file are inside the Advanced block
	adv := strings.Index(page, `id="adv"`)
	if adv < 0 || strings.Index(page, `id="preview-cmd"`) < adv {
		t.Fatal("preview is not inside Advanced")
	}
	js := string(e.do(t, "GET", "/app.js", "").body)
	for _, s := range []string{"function showTab", `showTab("monitor")`, "function setAdvanced",
		"function spark", `"/api/metrics"`, `e.type === "metric"`, // tile charts from /api/metrics + SSE
		`tile("Context"`, `tile("VRAM"`, `tile("Decode speed"`, `tile("Draft acceptance"`,
		`tile("Requests"`, `tile("Tool calls"`, `tile("Failed tool calls"`, `tile("Upstream errors"`,
	} {
		if !strings.Contains(js, s) {
			t.Fatalf("app.js has no %q", s)
		}
	}
}

func TestChatForwardsToProxy(t *testing.T) {
	e := newEnv(t, true, "FAKE_STREAM_MS=5")
	// no server: the proxy answers 502 (upstream down), passed through
	want(t, e.do(t, "POST", "/api/chat", `{"messages":[{"role":"user","content":"hi"}]}`), 502)
	s := openSSE(t, e)
	want(t, e.do(t, "POST", "/api/server/start", `{"profileId":"m-default"}`), 202)
	s.waitType(t, "server", "ready")
	before := e.app.Status(context.Background(), false).Proxy.Stats.ChatRequests

	r := e.do(t, "POST", "/api/chat", `{"stream":true,"messages":[{"role":"user","content":"hi"}]}`)
	want(t, r, 200)
	body := string(r.body)
	if !strings.HasPrefix(r.header.Get("Content-Type"), "text/event-stream") || !strings.Contains(body, `"reasoning_content"`) ||
		!strings.Contains(body, `"Hello `) || !strings.Contains(body, `"completion_tokens"`) || !strings.HasSuffix(body, "data: [DONE]\n\n") {
		t.Fatalf("%s: %s", r.header.Get("Content-Type"), body)
	}
	r = e.do(t, "POST", "/api/chat", `{"messages":[{"role":"user","content":"hi"}]}`)
	want(t, r, 200)
	if !strings.Contains(string(r.body), `"content":"ok"`) {
		t.Fatalf("%s", r.body)
	}
	if got := e.app.Status(context.Background(), false).Proxy.Stats.ChatRequests; got != before+2 {
		t.Fatalf("proxy saw %d chat requests, want %d", got-before, 2)
	}
	// same checks as the rest of the API
	want(t, e.do(t, "POST", "/api/chat", `{}`, "Content-Type", "text/plain"), 415)
	want(t, e.do(t, "POST", "/api/chat", `{}`, "Origin", "http://evil.example"), 403)
	want(t, e.do(t, "GET", "/api/chat", ""), 404)

	// a client abort (Stop in the page) cancels the request at the server
	ctx, cancel := context.WithCancel(context.Background())
	req, _ := http.NewRequestWithContext(ctx, "POST", e.base+"/api/chat", strings.NewReader(`{"stream":true,"messages":[]}`))
	req.Header.Set("Content-Type", "application/json")
	res, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	line, err := bufio.NewReader(res.Body).ReadString('\n')
	if err != nil || !strings.HasPrefix(line, "data: ") {
		t.Fatalf("%q %v", line, err)
	}
	cancel()
	res.Body.Close()
	deadline := time.Now().Add(5 * time.Second)
	for {
		var logs []string
		e.do(t, "GET", "/api/logs?n=50", "").json(t, &logs)
		if strings.Contains(strings.Join(logs, "\n"), "cancelled by client") {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("server did not see the abort: %v", logs)
		}
		time.Sleep(20 * time.Millisecond)
	}
}

func TestPageHasChatTab(t *testing.T) {
	e := newEnv(t, false)
	page := string(e.do(t, "GET", "/", "").body)
	for _, s := range []string{
		`id="tab-btn-chat"`, `id="tab-chat"`, // tab
		`id="chat-new"`, `id="chat-convs"`, // conversation list
		`id="chat-msgs"`, `id="chat-input"`, `id="chat-send"`, `id="chat-stop"`, `id="chat-off"`, // messages, input, Stop, disabled state
		`id="chat-side"`, `id="chat-system"`, `id="chat-temp"`, `id="chat-max-tokens"`, // settings panel
	} {
		if !strings.Contains(page, s) {
			t.Fatalf("index.html has no %q", s)
		}
	}
	js := string(e.do(t, "GET", "/app.js", "").body)
	for _, s := range []string{`const TABS = ["profiles", "monitor", "chat"]`, `fetch("/api/chat"`, "stream: true",
		"reasoning_content", "function renderMarkdown", "ChatLib.parseMarkdown", "function splitThink", "ctrl.abort()", `"Start a profile to chat"`, `store(CHAT_KEY`} {
		if !strings.Contains(js, s) {
			t.Fatalf("app.js has no %q", s)
		}
	}
}

// TestChatLibNode runs the node unit tests of web/chatlib.js (skipped without node).
func TestChatLibNode(t *testing.T) {
	node, err := exec.LookPath("node")
	if err != nil {
		t.Skip("node not on PATH")
	}
	out, err := exec.Command(node, "--test", filepath.Join("web", "chatlib.test.js")).CombinedOutput()
	if err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	if !strings.Contains(string(out), "fail 0") {
		t.Fatalf("%s", out)
	}
}

func TestUsageAPI(t *testing.T) {
	e := newEnv(t, true)
	r := e.do(t, "GET", "/api/usage", "")
	want(t, r, 200)
	if !strings.Contains(string(r.body), `"profiles":{}`) || strings.Contains(string(r.body), `"run"`) {
		t.Fatalf("%s", r.body)
	}
	want(t, e.do(t, "POST", "/api/usage/reset", `{"profileId":"m-default"}`), 200)
	want(t, e.do(t, "POST", "/api/usage/reset", `{"profileId":"nope"}`), 404)
	want(t, e.do(t, "POST", "/api/usage/reset", `{}`), 400)
	want(t, e.do(t, "POST", "/api/usage/reset", `{"profileId":"m-default"}`, "Content-Type", "text/plain"), 415)

	// pricing is part of the profile
	want(t, e.do(t, "PUT", "/api/profiles/m-default", `{"model":"m.ninfer","pricing":{"inPerMTok":0.5,"outPerMTok":1.5}}`), 200)
	var p app.ProfileView
	e.do(t, "GET", "/api/profiles/m-default", "").json(t, &p)
	if p.Pricing == nil || p.Pricing.InPerMTok != 0.5 || p.Pricing.OutPerMTok != 1.5 || p.Pricing.CachedInPerMTok != nil {
		t.Fatalf("%+v", p.Pricing)
	}
	want(t, e.do(t, "PUT", "/api/profiles/m-default", `{"model":"m.ninfer","pricing":{"inPerMTok":-1,"outPerMTok":1}}`), 400)
	want(t, e.do(t, "PUT", "/api/profiles/m-default", `{"model":"m.ninfer","pricing":{"inPerMTok":"cheap","outPerMTok":1}}`), 400)
	e.do(t, "GET", "/api/profiles/m-default", "").json(t, &p)
	if p.Pricing == nil || p.Pricing.InPerMTok != 0.5 {
		t.Fatalf("rejected saves changed the pricing: %+v", p.Pricing)
	}
}

func TestPageHasUsage(t *testing.T) {
	e := newEnv(t, false)
	page := string(e.do(t, "GET", "/", "").body)
	for _, s := range []string{`id="usage-box"`, `id="btn-usage-reset"`, `id="f-price-in"`, `id="f-price-cached"`, `id="f-price-out"`,
		`id="usage-cost"`, "$ per 1M tokens"} {
		if !strings.Contains(page, s) {
			t.Fatalf("index.html has no %q", s)
		}
	}
	js := string(e.do(t, "GET", "/app.js", "").body)
	for _, s := range []string{`api("GET", "/api/usage")`, `"/api/usage/reset"`, `e.type === "usage"`, `tile("Tokens"`,
		"ChatLib.pricingFrom(", "ChatLib.usageCost(", "if (S.priceError || S.optionError) throw"} {
		if !strings.Contains(js, s) {
			t.Fatalf("app.js has no %q", s)
		}
	}
}

// Stage 38.5: the Power tile and the energy lines.
func TestPageHasPowerAndEnergy(t *testing.T) {
	e := newEnv(t, false)
	page := string(e.do(t, "GET", "/", "").body)
	for _, s := range []string{`id="usage-energy-box" hidden`, `id="usage-energy"`, `id="usage-energy-req"`, "GPU energy"} {
		if !strings.Contains(page, s) {
			t.Fatalf("index.html has no %q", s)
		}
	}
	js := string(e.do(t, "GET", "/app.js", "").body)
	for _, s := range []string{`tile("Power"`, `id: "t-power"`, "power: !!ht.power", "ChatLib.runGpu(S.gpus, ", "ChatLib.energyLine(tot)"} {
		if !strings.Contains(js, s) {
			t.Fatalf("app.js has no %q", s)
		}
	}
	lib := string(e.do(t, "GET", "/chatlib.js", "").body)
	for _, s := range []string{"function powerTile", "function energyLine", " total`", `"sampled while a server runs"`} {
		if !strings.Contains(lib, s) {
			t.Fatalf("chatlib.js has no %q", s)
		}
	}
}

func TestPageHasFavoriteToggle(t *testing.T) {
	e := newEnv(t, false)
	if page := string(e.do(t, "GET", "/", "").body); !strings.Contains(page, `<symbol id="i-star"`) {
		t.Fatal("index.html has no star icon")
	}
	js := string(e.do(t, "GET", "/app.js", "").body)
	for _, s := range []string{"function toggleFavorite", "/favorite`", `icon("star")`, "ChatLib.sortProfiles(S.profiles, ", "delete p.favorite"} {
		if !strings.Contains(js, s) {
			t.Fatalf("app.js has no %q", s)
		}
	}
	if css := string(e.do(t, "GET", "/style.css", "").body); !strings.Contains(css, ".pcard .fav.on") {
		t.Fatal("style.css has no favorite style")
	}
}

func TestPageHasChatAttachments(t *testing.T) {
	e := newEnv(t, false)
	page := string(e.do(t, "GET", "/", "").body)
	for _, s := range []string{`id="chat-attach-btn"`, `id="chat-file"`, `id="chat-attach"`, `id="chat-attach-err"`,
		`<script src="chatlib.js"></script>`} {
		if !strings.Contains(page, s) {
			t.Fatalf("index.html has no %q", s)
		}
	}
	if strings.Index(page, `src="chatlib.js"`) > strings.Index(page, `src="app.js"`) {
		t.Fatal("chatlib.js must load before app.js")
	}
	r := e.do(t, "GET", "/chatlib.js", "")
	want(t, r, 200)
	if !strings.Contains(r.header.Get("Content-Type"), "javascript") || !strings.Contains(string(r.body), "function buildContent") {
		t.Fatalf("%s", r.header.Get("Content-Type"))
	}
	want(t, e.do(t, "GET", "/chatlib.test.js", ""), 404)
	js := string(e.do(t, "GET", "/app.js", "").body)
	for _, s := range []string{"ChatLib.buildContent(m.content, m.attachments", "ChatLib.attachText(", `addEventListener("paste"`, `addEventListener("drop"`} {
		if !strings.Contains(js, s) {
			t.Fatalf("app.js has no %q", s)
		}
	}
}

// Image attachments (§5.5): full-size view, IndexedDB store, scaling, disabled without image input.
func TestPageHasChatImages(t *testing.T) {
	e := newEnv(t, false)
	page := string(e.do(t, "GET", "/", "").body)
	if !strings.Contains(page, `<dialog id="img-view"`) {
		t.Fatal("index.html has no image view")
	}
	js := string(e.do(t, "GET", "/app.js", "").body)
	for _, s := range []string{`indexedDB.open("infer-hub-chat"`, "createImageBitmap(f)", "ChatLib.scaleSize(", "ChatLib.encodeType(",
		"ChatLib.imageType(f.name, f.type)", "ChatLib.checkImage(", `"Turn on Image input in the profile"`,
		"function chatVision", "ChatLib.buildContent(m.content, m.attachments, urlOf)", "imgDelete([...ids])", "imgLoad().then(renderMsgs)", "imgPut(a.id"} {
		if !strings.Contains(js, s) {
			t.Fatalf("app.js has no %q", s)
		}
	}
	lib := string(e.do(t, "GET", "/chatlib.js", "").body)
	for _, s := range []string{"MAX_IMAGE_BYTES = 20 * 1024 * 1024", "MAX_IMAGE_SIDE = 2048", "function imageIds"} {
		if !strings.Contains(lib, s) {
			t.Fatalf("chatlib.js has no %q", s)
		}
	}
}

// /api/chat takes up to 64 MiB (images in the history); other endpoints keep 1 MiB.
func TestChatBodyLimit(t *testing.T) {
	e := newEnv(t, true)
	body := func(n int) string { return `{"messages":[{"role":"user","content":"` + strings.Repeat("a", n) + `"}]}` }
	r := e.do(t, "POST", "/api/chat", body(65<<20))
	want(t, r, 413)
	if !strings.Contains(string(r.body), "request too large (max 64 MiB)") {
		t.Fatalf("%s", r.body)
	}
	// other endpoints: 413 just above 1 MiB
	want(t, e.do(t, "POST", "/api/preview", `{"id":"`+strings.Repeat("a", maxBody)+`"}`), 413)
	want(t, e.do(t, "POST", "/api/profiles", `{"id":"`+strings.Repeat("a", maxBody)+`"}`), 413)

	s := openSSE(t, e)
	want(t, e.do(t, "POST", "/api/server/start", `{"profileId":"m-default"}`), 202)
	s.waitType(t, "server", "ready")
	r = e.do(t, "POST", "/api/chat", body(2<<20))
	want(t, r, 200)
	if !strings.Contains(string(r.body), `"content":"ok"`) {
		t.Fatalf("%s", r.body)
	}
	// just under the limit still reaches the server
	want(t, e.do(t, "POST", "/api/chat", body(maxChatBody-100)), 200)
}

// Image input switch (§5.5): basic-view switch, Advanced fields, and the API warning about cpu on Inkling 2.
func TestPageHasVisionSwitch(t *testing.T) {
	e := newEnv(t, true)
	page := string(e.do(t, "GET", "/", "").body)
	for _, s := range []string{`id="f-vision"`, "Image input", `id="vision-hint"`} {
		if !strings.Contains(page, s) {
			t.Fatalf("index.html has no %q", s)
		}
	}
	if strings.Index(page, `id="f-vision"`) > strings.Index(page, `id="adv"`) {
		t.Fatal("Image input switch must be in the basic view")
	}
	js := string(e.do(t, "GET", "/app.js", "").body)
	for _, s := range []string{"function setVision", "ChatLib.defaultVisionResidency(S.catalog.family)", "o.vision = true",
		`optionField("vision-residency")`, `"vision-max-merged"`, "Uses a little GPU memory (~0.2 GiB)."} {
		if !strings.Contains(js, s) {
			t.Fatalf("app.js has no %q", s)
		}
	}
	r := e.do(t, "POST", "/api/profiles", `{"id":"ink","model":"Inkling-2-Mini.ninfer","options":{"vision":true,"vision-residency":"cpu"}}`)
	want(t, r, 201)
	if !strings.Contains(string(r.body), "vision-residency cpu is not supported on Inkling 2") {
		t.Fatalf("%s", r.body)
	}
	want(t, e.do(t, "PUT", "/api/profiles/ink", `{"id":"ink","model":"Inkling-2-Mini.ninfer","options":{"vision":true,"vision-residency":"overlay"}}`), 200)
	var pv app.Preview
	e.do(t, "POST", "/api/preview", `{"id":"q","model":"m.ninfer","options":{"vision":true,"vision-residency":"cpu","vision-max-merged":512}}`).json(t, &pv)
	if !pv.OK || !strings.Contains(pv.Ini, "vision = true\nvision-max-merged = 512\nvision-residency = cpu\n") {
		t.Fatalf("%+v", pv)
	}
}

// Measured result vs. vision (§5.5, Stage 13.5): mismatch hint in the measured box and under the switch.
func TestPageHasVisionMismatchHint(t *testing.T) {
	e := newEnv(t, true)
	page := string(e.do(t, "GET", "/", "").body)
	for _, s := range []string{`id="vision-mismatch"`, `id="measured-mismatch"`} {
		if !strings.Contains(page, s) {
			t.Fatalf("index.html has no %q", s)
		}
	}
	if strings.Index(page, `id="vision-mismatch"`) > strings.Index(page, `id="adv"`) {
		t.Fatal("vision mismatch hint must be in the basic view")
	}
	js := string(e.do(t, "GET", "/chatlib.js", "").body)
	for _, s := range []string{"function visionMismatch", "Measured without image input", "Measured with image input (",
		"run Find max context again for the context that fits."} {
		if !strings.Contains(js, s) {
			t.Fatalf("chatlib.js has no %q", s)
		}
	}
	app := string(e.do(t, "GET", "/app.js", "").body)
	for _, s := range []string{"ChatLib.visionMismatch(", "with image input (${m.vision})"} {
		if !strings.Contains(app, s) {
			t.Fatalf("app.js has no %q", s)
		}
	}
}

// Stage 22.6: the Basalt Python routes and the Settings block.
func TestBasaltPythonRoutesAndPage(t *testing.T) {
	e := newEnv(t, true)
	var st app.BasaltPython
	r := e.do(t, "GET", "/api/basalt/python", "")
	want(t, r, 200)
	r.json(t, &st)
	if st.Source != "" || st.Envs == nil || len(st.Envs) != 0 {
		t.Fatalf("%+v", st)
	}
	want(t, e.do(t, "POST", "/api/basalt/python/prepare", "{}"), 409) // no basalt.exe
	want(t, e.do(t, "POST", "/api/basalt/python/prepare", "{}", "Origin", "http://evil.example"), 403)
	want(t, e.do(t, "DELETE", "/api/basalt/python/envs/0123456789ab", ""), 404)
	page := string(e.do(t, "GET", "/", "").body)
	for _, s := range []string{`id="s-pyenv"`, `id="btn-py-prepare"`, "Prepare Python", `id="s-pyenv-log"`, `id="s-pyenv-list"`,
		"<code>pyproject.toml</code>", "3.12+ for Basalt 0.8.0+"} {
		if !strings.Contains(page, s) {
			t.Fatalf("index.html has no %q", s)
		}
	}
	js := string(e.do(t, "GET", "/app.js", "").body)
	for _, s := range []string{`api("GET", "/api/basalt/python")`, `api("POST", "/api/basalt/python/prepare", {})`, "/api/basalt/python/envs/",
		`e.type === "python-prepare"`, "function pythonText(", "from the install's .venv", "at the first start",
		"no requirements.txt or pyproject.toml in the install", "ChatLib.pythonMethod(c.pythonMethod)", "pythonMethod: st.method",
		"ChatLib.pythonMethod(e.marker.method)"} {
		if !strings.Contains(strings.ReplaceAll(js, "`", `"`), strings.ReplaceAll(s, "`", `"`)) {
			t.Fatalf("app.js has no %q", s)
		}
	}
}

// Stage 25.5: the Monitor's Memory tile after VRAM, fed by the mem samples (/api/metrics and
// the SSE metric event) and by status.host without samples.
func TestPageHasMemoryTile(t *testing.T) {
	e := newEnv(t, false)
	js := string(e.do(t, "GET", "/app.js", "").body)
	for _, s := range []string{`tile("Memory"`, `id: "t-mem"`, "ChatLib.hostTiles(m, { busy, host: st && st.host", "m.mem || []", "d.mem", "st.host", "MAX_MEM_SAMPLES = 300"} {
		if !strings.Contains(js, s) {
			t.Fatalf("app.js has no %q", s)
		}
	}
	if v, m := strings.Index(js, `tile("VRAM"`), strings.Index(js, `tile("Memory"`); v < 0 || m < v {
		t.Fatal("Memory tile is not after VRAM")
	}
	lib := string(e.do(t, "GET", "/chatlib.js", "").body)
	for _, s := range []string{"GiB free", " GiB server", "function memTile"} {
		if !strings.Contains(lib, s) {
			t.Fatalf("chatlib.js has no %q", s)
		}
	}
}

// Stage 26.3: the Monitor's Prefill tile right after Decode speed, same for both engines.
func TestPageHasPrefillTile(t *testing.T) {
	e := newEnv(t, false)
	js := string(e.do(t, "GET", "/app.js", "").body)
	for _, s := range []string{"ChatLib.prefillTile(m.requests)", `id: "t-prefill"`, `trend("prefill")`} {
		if !strings.Contains(js, s) {
			t.Fatalf("app.js has no %q", s)
		}
	}
	d, p, a := strings.Index(js, `tile("Decode speed"`), strings.Index(js, `tile("Prefill"`), strings.Index(js, `tile("Draft acceptance"`)
	if d < 0 || p < d || a < p {
		t.Fatal("Prefill tile is not between Decode speed and Draft acceptance")
	}
	lib := string(e.do(t, "GET", "/chatlib.js", "").body)
	for _, s := range []string{"function prefillTile", "needs a prompt ≥ ", " new tokens", " prompt`", "${size} / "} {
		if !strings.Contains(lib, s) {
			t.Fatalf("chatlib.js has no %q", s)
		}
	}
}

// Stage 29, 30: every tile chart is a line over a fixed time window; the sample limits in the
// page equal the app's.
func TestPageHasChartWindows(t *testing.T) {
	e := newEnv(t, false)
	js := string(e.do(t, "GET", "/app.js", "").body)
	for _, s := range []string{"function spark(", "ChatLib.timeLine(t.samples", "hostLine(ht.vram)", "hostLine(ht.mem)",
		"ChatLib.trendLine(m.requests", `trend("decode")`, `trend("prefill")`, `trend("accept", 100)`,
		`trend("acceptBasalt", 100)`, `trend("expertHit", 100)`, "ChatLib.rateLine(m.requests",
		fmt.Sprintf("MAX_REQUEST_SAMPLES = %d ", app.MaxRequestSamples),
		fmt.Sprintf("MAX_VRAM_SAMPLES = %d ", app.MaxVRAMSamples),
		fmt.Sprintf("MAX_MEM_SAMPLES = %d ", app.MaxMemSamples),
	} {
		if !strings.Contains(js, s) {
			t.Fatalf("app.js has no %q", s)
		}
	}
	for _, s := range []string{"function bars(", "minuteBars"} {
		if strings.Contains(js, s) {
			t.Fatalf("app.js still has %q", s)
		}
	}
}

// Stage 30.3: the log is collapsed until its head is clicked.
func TestPageHasCollapsibleLog(t *testing.T) {
	e := newEnv(t, false)
	for path, want := range map[string][]string{
		"/":          {`<section class="card logcard collapsed" id="log-card">`, `id="log-toggle" type="button" aria-expanded="false" aria-controls="log"`},
		"/app.js":    {`$("log-toggle").onclick = toggleLog`, "if (!logOpen()) return"},
		"/style.css": {".logcard.collapsed .log { display: none; }"},
	} {
		body := string(e.do(t, "GET", path, "").body)
		for _, s := range want {
			if !strings.Contains(body, s) {
				t.Fatalf("%s has no %q", path, s)
			}
		}
	}
}

// Stage 27.2: the Monitor's tiles sit in three groups (Engine, Host, Clients) filled from
// ChatLib.monitorGroups; the Server tile is gone, its content is the Engine head.
func TestPageHasMonitorGroups(t *testing.T) {
	e := newEnv(t, false)
	page := string(e.do(t, "GET", "/", "").body)
	at := strings.Index(page, `<div class="groups" id="stats">`)
	for _, g := range []string{"engine", "host", "clients"} {
		i := strings.Index(page, `<section class="group `+g+`" id="g-`+g+`">`)
		if at < 0 || i < at {
			t.Fatalf("index.html: group %s missing or out of order", g)
		}
		at = i
	}
	js := string(e.do(t, "GET", "/app.js", "").body)
	for _, s := range []string{"ChatLib.monitorGroups(st, { profiles: S.profiles, gpus: S.gpus, now, power: !!ht.power })", "function groupHead",
		"engineBadge(h.engine)", "loadUsage() // and the run's token counters", `" · last run "`, `"through the proxy "`, `" (not listening)"`, "S.gpus = gs"} {
		if !strings.Contains(js, s) {
			t.Fatalf("app.js has no %q", s)
		}
	}
	if strings.Contains(js, `tile("Server"`) {
		t.Fatal("app.js still has the Server tile")
	}
	lib := string(e.do(t, "GET", "/chatlib.js", "").body)
	for _, s := range []string{`title: "Engine"`, `title: "Host"`, `title: "Clients"`, `"not running"`, `"this run"`, `"last run"`} {
		if !strings.Contains(lib, s) {
			t.Fatalf("chatlib.js has no %q", s)
		}
	}
	// every tile a group can name is rendered with that id
	for _, id := range regexp.MustCompile(`"t-[a-z]+"`).FindAllString(lib, -1) {
		if !strings.Contains(js, "id: "+id) {
			t.Fatalf("app.js has no tile with id %s", id)
		}
	}
	css := string(e.do(t, "GET", "/style.css", "").body)
	for _, s := range []string{"--tint-engine:", "--tint-host:", "--tint-clients:", ".group.engine", ".group.host", ".group.clients",
		"(max-width: 1099.98px)", "(max-width: 639.98px)"} {
		if !strings.Contains(css, s) {
			t.Fatalf("style.css has no %q", s)
		}
	}
}

// The header's buttons wrap as one group, and from 1100 px not at all: a long profile name is
// cut instead of pushing the gear to a second row.
func TestPageHeaderKeepsButtonsTogether(t *testing.T) {
	e := newEnv(t, false)
	page := string(e.do(t, "GET", "/", "").body)
	at := strings.Index(page, `<div class="top-actions">`)
	end := strings.Index(page, "</header>")
	for _, id := range []string{"btn-restart", "btn-stop", "btn-theme", "btn-settings"} {
		if i := strings.Index(page, `id="`+id+`"`); at < 0 || i < at || i > end {
			t.Fatalf("index.html: %s is not in .top-actions", id)
		}
	}
	css := string(e.do(t, "GET", "/style.css", "").body)
	for _, s := range []string{"(min-width: 1100px)", ".topbar { flex-wrap: nowrap; }", ".top-actions {"} {
		if !strings.Contains(css, s) {
			t.Fatalf("style.css has no %q", s)
		}
	}
}

func TestPageHasRescanAboveProfileList(t *testing.T) {
	e := newEnv(t, false)
	page := string(e.do(t, "GET", "/", "").body)
	at, end := strings.Index(page, `<div class="list-tools">`), strings.Index(page, `id="profile-list"`)
	if i := strings.Index(page, `id="btn-rescan-list"`); at < 0 || i < at || i > end {
		t.Fatal("index.html: btn-rescan-list is not in .list-tools")
	}
	js := string(e.do(t, "GET", "/app.js", "").body)
	for _, s := range []string{`$("btn-rescan-list").onclick = rescan`, `$("btn-rescan-list").disabled = !ready`} {
		if !strings.Contains(js, s) {
			t.Fatalf("app.js has no %q", s)
		}
	}
}
