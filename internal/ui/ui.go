// Package ui serves the embedded web page, the JSON API under /api and server-sent events at
// /api/events. It binds to 127.0.0.1 only; Host and Origin checks block DNS rebinding and
// cross-site requests, and POST/PUT bodies must be application/json.
package ui

import (
	"embed"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"strconv"
	"strings"
	"sync/atomic"
	"time"

	"infer-hub/internal/app"
	"infer-hub/internal/config"
	"infer-hub/internal/ports"
)

// The page's files; web/chatlib.test.js (node tests) is left out.
//
//go:embed web/index.html web/app.js web/chatlib.js web/style.css web/favicon.png web/favicon.ico web/favicon-active.ico
var webFS embed.FS

// Request body limits: the Chat tab sends images as data: URLs in the history, so /api/chat
// takes as much as the proxy does (64 MiB); every other endpoint keeps 1 MiB.
const (
	maxBody     = 1 << 20
	maxChatBody = 64 << 20
)

// PingInterval is how often an idle SSE stream gets a comment line.
var PingInterval = 15 * time.Second

// Server is the UI HTTP server.
type Server struct {
	app  *app.App
	port atomic.Int32
	srv  *http.Server
	ln   net.Listener
}

// New creates the server; call Listen, then Serve.
func New(a *app.App) *Server {
	s := &Server{app: a}
	s.srv = &http.Server{Handler: s.Handler(), ReadHeaderTimeout: 30 * time.Second}
	return s
}

// Listen binds 127.0.0.1:port (0 = any free port) and returns the bound port.
func (s *Server) Listen(port int) (int, error) {
	ln, err := net.Listen("tcp", net.JoinHostPort(ports.Host, strconv.Itoa(port)))
	if err != nil {
		return 0, err
	}
	s.ln = ln
	p := ln.Addr().(*net.TCPAddr).Port
	s.port.Store(int32(p))
	return p, nil
}

// URL is the address of the page.
func (s *Server) URL() string {
	return "http://" + ports.Host + ":" + strconv.Itoa(int(s.port.Load())) + "/"
}

// Serve blocks until Close.
func (s *Server) Serve() error {
	err := s.srv.Serve(s.ln)
	if errors.Is(err, http.ErrServerClosed) {
		return nil
	}
	return err
}

// Close closes the listener and all connections (SSE streams included).
func (s *Server) Close() error { return s.srv.Close() }

// Handler is the full handler with the security checks.
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	sub, err := fs.Sub(webFS, "web")
	if err != nil {
		panic(err)
	}
	static := http.FileServerFS(sub)
	mux.HandleFunc("GET /{$}", func(w http.ResponseWriter, r *http.Request) { serveStatic(static, w, r) })
	mux.HandleFunc("GET /{file}", func(w http.ResponseWriter, r *http.Request) { serveStatic(static, w, r) })

	mux.HandleFunc("GET /api/events", s.events)
	mux.HandleFunc("GET /api/status", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, 200, s.app.Status(r.Context(), true))
	})
	mux.HandleFunc("GET /api/settings", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, 200, app.SettingsResult{Settings: s.app.Settings(), Setup: s.app.SetupState()})
	})
	mux.HandleFunc("PUT /api/settings", func(w http.ResponseWriter, r *http.Request) {
		body, ok := readBody(w, r)
		if !ok {
			return
		}
		res, e := s.app.UpdateSettings(r.Context(), body)
		reply(w, 200, res, e)
	})
	mux.HandleFunc("POST /api/settings/check", func(w http.ResponseWriter, r *http.Request) {
		body, ok := readBody(w, r)
		if !ok {
			return
		}
		res, e := s.app.CheckSettings(r.Context(), body)
		reply(w, 200, res, e)
	})
	mux.HandleFunc("POST /api/pick", func(w http.ResponseWriter, r *http.Request) {
		body, ok := readBody(w, r)
		if !ok {
			return
		}
		var q struct{ Kind, Start string }
		if err := json.Unmarshal(body, &q); err != nil {
			writeJSON(w, 400, map[string]string{"error": "invalid JSON: " + err.Error()})
			return
		}
		res, e := s.app.PickPath(r.Context(), q.Kind, q.Start)
		reply(w, 200, res, e)
	})
	mux.HandleFunc("GET /api/basalt/python", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, 200, s.app.BasaltPythonState(r.Context()))
	})
	mux.HandleFunc("POST /api/basalt/python/prepare", func(w http.ResponseWriter, r *http.Request) {
		res, e := s.app.PreparePython()
		reply(w, 202, res, e)
	})
	mux.HandleFunc("DELETE /api/basalt/python/envs/{hash}", func(w http.ResponseWriter, r *http.Request) {
		h := r.PathValue("hash")
		reply(w, 200, map[string]string{"deleted": h}, s.app.DeletePythonEnv(h))
	})
	mux.HandleFunc("GET /api/models", func(w http.ResponseWriter, r *http.Request) {
		ms, e := s.app.Models()
		reply(w, 200, ms, e)
	})
	mux.HandleFunc("POST /api/models/rescan", func(w http.ResponseWriter, r *http.Request) {
		res, e := s.app.Rescan()
		reply(w, 200, res, e)
	})
	mux.HandleFunc("GET /api/profiles", func(w http.ResponseWriter, r *http.Request) {
		ps, e := s.app.Profiles()
		reply(w, 200, ps, e)
	})
	mux.HandleFunc("POST /api/profiles", func(w http.ResponseWriter, r *http.Request) {
		p, ok := readProfile(w, r)
		if !ok {
			return
		}
		if p.Source == "" {
			p.Source = config.SourceUser
		}
		res, e := s.app.CreateProfile(p)
		reply(w, 201, res, e)
	})
	mux.HandleFunc("GET /api/profiles/{id}", func(w http.ResponseWriter, r *http.Request) {
		res, e := s.app.Profile(r.PathValue("id"))
		reply(w, 200, res, e)
	})
	mux.HandleFunc("PUT /api/profiles/{id}", func(w http.ResponseWriter, r *http.Request) {
		p, ok := readProfile(w, r)
		if !ok {
			return
		}
		res, e := s.app.PutProfile(r.PathValue("id"), p)
		reply(w, 200, res, e)
	})
	mux.HandleFunc("PUT /api/profiles/{id}/favorite", func(w http.ResponseWriter, r *http.Request) {
		var in struct {
			Favorite *bool `json:"favorite"`
		}
		if !readInto(w, r, &in) {
			return
		}
		if in.Favorite == nil {
			writeJSON(w, 400, map[string]string{"error": `body must be {"favorite": true|false}`})
			return
		}
		res, e := s.app.SetFavorite(r.PathValue("id"), *in.Favorite)
		reply(w, 200, res, e)
	})
	mux.HandleFunc("DELETE /api/profiles/{id}", func(w http.ResponseWriter, r *http.Request) {
		id := r.PathValue("id")
		reply(w, 200, map[string]string{"deleted": id}, s.app.DeleteProfile(id))
	})
	mux.HandleFunc("GET /api/options/catalog", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, 200, s.app.Catalog(r.URL.Query().Get("model")))
	})
	mux.HandleFunc("POST /api/preview", func(w http.ResponseWriter, r *http.Request) {
		p, ok := readProfile(w, r)
		if !ok {
			return
		}
		writeJSON(w, 200, s.app.Preview(p))
	})
	mux.HandleFunc("GET /api/usage", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, 200, s.app.Usage())
	})
	mux.HandleFunc("POST /api/usage/reset", func(w http.ResponseWriter, r *http.Request) {
		var in struct {
			ProfileID string `json:"profileId"`
		}
		if !readInto(w, r, &in) {
			return
		}
		if in.ProfileID == "" {
			writeJSON(w, 400, map[string]string{"error": "profileId is required"})
			return
		}
		res, e := s.app.ResetUsage(in.ProfileID)
		reply(w, 200, res, e)
	})
	mux.HandleFunc("GET /api/metrics", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, 200, s.app.Metrics())
	})
	mux.HandleFunc("GET /api/logs", func(w http.ResponseWriter, r *http.Request) {
		n, err := strconv.Atoi(r.URL.Query().Get("n"))
		if err != nil || n <= 0 || n > 2000 {
			n = 500
		}
		writeJSON(w, 200, s.app.LogTail(n))
	})
	mux.HandleFunc("POST /api/server/start", func(w http.ResponseWriter, r *http.Request) {
		var in struct {
			ProfileID string `json:"profileId"`
		}
		if !readInto(w, r, &in) {
			return
		}
		reply(w, 202, s.app.Status(r.Context(), false), s.app.StartServer(in.ProfileID))
	})
	mux.HandleFunc("POST /api/server/restart", func(w http.ResponseWriter, r *http.Request) {
		var in struct {
			ProfileID string `json:"profileId"`
		}
		if !readInto(w, r, &in) {
			return
		}
		reply(w, 202, s.app.Status(r.Context(), false), s.app.RestartServer(in.ProfileID))
	})
	mux.HandleFunc("POST /api/server/stop", func(w http.ResponseWriter, r *http.Request) {
		s.app.StopServer()
		writeJSON(w, 200, s.app.Status(r.Context(), false))
	})
	mux.HandleFunc("POST /api/server/kill-orphan", func(w http.ResponseWriter, r *http.Request) {
		o, e := s.app.KillOrphan(r.Context())
		reply(w, 200, map[string]any{"killed": o}, e)
	})
	mux.HandleFunc("GET /api/failures", func(w http.ResponseWriter, r *http.Request) {
		l, e := s.app.Failures()
		reply(w, 200, l, e)
	})
	mux.HandleFunc("GET /api/failures/{id}", func(w http.ResponseWriter, r *http.Request) {
		b, e := s.app.FailureRaw(r.PathValue("id"))
		if e != nil {
			reply(w, 0, nil, e)
			return
		}
		w.Header().Set("Content-Type", "application/json; charset=utf-8")
		w.Header().Set("Cache-Control", "no-store")
		w.Write(b)
	})
	mux.HandleFunc("GET /api/failures/{id}/replay-command", func(w http.ResponseWriter, r *http.Request) {
		c, e := s.app.ReplayCommand(r.PathValue("id"))
		reply(w, 200, map[string]string{"command": c}, e)
	})
	mux.HandleFunc("DELETE /api/failures/{id}", func(w http.ResponseWriter, r *http.Request) {
		id := r.PathValue("id")
		reply(w, 200, map[string]string{"deleted": id}, s.app.DeleteFailure(id))
	})
	mux.HandleFunc("GET /api/gpu", func(w http.ResponseWriter, r *http.Request) {
		gs, e := s.app.GPUs(r.Context())
		reply(w, 200, gs, e)
	})
	mux.HandleFunc("GET /api/tuner", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, 200, s.app.TunerStatus())
	})
	mux.HandleFunc("POST /api/tuner/start", func(w http.ResponseWriter, r *http.Request) {
		var in app.TunerRequest
		if !readInto(w, r, &in) {
			return
		}
		st, e := s.app.StartTuner(in)
		reply(w, 202, st, e)
	})
	mux.HandleFunc("POST /api/tuner/cancel", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, 200, s.app.CancelTuner())
	})
	mux.HandleFunc("POST /api/tuner/save", func(w http.ResponseWriter, r *http.Request) {
		var in struct {
			ID   string `json:"id"`
			Name string `json:"name"`
		}
		if !readInto(w, r, &in) {
			return
		}
		pv, e := s.app.SaveTunerProfile(in.ID, in.Name)
		reply(w, 201, pv, e)
	})
	mux.HandleFunc("POST /api/chat", s.chat)
	mux.HandleFunc("/api/", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, 404, map[string]string{"error": "not found"})
	})
	return s.guard(mux)
}

// guard applies the Host / Origin / content-type checks and common headers.
func (s *Server) guard(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		port := strconv.Itoa(int(s.port.Load()))
		host := strings.ToLower(r.Host)
		if host != "127.0.0.1:"+port && host != "localhost:"+port {
			writeJSON(w, 403, map[string]string{"error": "forbidden host"})
			return
		}
		if r.Method != http.MethodGet && r.Method != http.MethodHead {
			if o := r.Header.Get("Origin"); o != "" && o != "http://127.0.0.1:"+port && o != "http://localhost:"+port {
				writeJSON(w, 403, map[string]string{"error": "forbidden origin"})
				return
			}
			// a cross-site form can POST text/plain without a CORS preflight
			if r.Method == http.MethodPost || r.Method == http.MethodPut {
				ct := strings.ToLower(strings.TrimSpace(r.Header.Get("Content-Type")))
				if ct != "application/json" && !strings.HasPrefix(ct, "application/json;") {
					writeJSON(w, 415, map[string]string{"error": "content-type must be application/json"})
					return
				}
			}
		}
		h := w.Header()
		h.Set("X-Content-Type-Options", "nosniff")
		h.Set("X-Frame-Options", "DENY")
		h.Set("Referrer-Policy", "no-referrer")
		next.ServeHTTP(w, r)
	})
}

// chat forwards a chat completion from the Chat tab to the proxy (same origin for the page, so
// no CORS), so it is seen by the proxy, stats and failure capture like any client. Streams are
// flushed as they arrive; a client abort cancels the upstream request.
func (s *Server) chat(w http.ResponseWriter, r *http.Request) {
	st := s.app.Settings()
	if !st.AutostartProxy { // another program may hold the port
		writeJSON(w, 503, map[string]string{"error": "the proxy is off (Settings, Advanced)"})
		return
	}
	if px := s.app.Status(r.Context(), false).Proxy; !px.Listening {
		// the port is held by another program: do not talk to it
		writeJSON(w, 503, map[string]string{"error": fmt.Sprintf("the proxy is not listening on port %d: %s", px.Port, px.Error)})
		return
	}
	target, err := url.Parse(app.ProxyURL(st.ProxyPort))
	if err != nil {
		writeJSON(w, 500, map[string]string{"error": err.Error()})
		return
	}
	r.Body = http.MaxBytesReader(w, r.Body, maxChatBody)
	rp := &httputil.ReverseProxy{
		Rewrite: func(pr *httputil.ProxyRequest) {
			pr.Out.URL.Scheme, pr.Out.URL.Host = target.Scheme, target.Host
			pr.Out.URL.Path, pr.Out.URL.RawPath = target.Path+"/chat/completions", ""
			pr.Out.URL.RawQuery = ""
			pr.Out.Host = target.Host
			for _, h := range []string{"Cookie", "Origin", "Referer"} {
				pr.Out.Header.Del(h)
			}
		},
		FlushInterval: -1,
		ErrorHandler: func(w http.ResponseWriter, r *http.Request, err error) {
			if r.Context().Err() != nil {
				return // the page stopped the request
			}
			var mb *http.MaxBytesError
			if errors.As(err, &mb) {
				writeJSON(w, 413, map[string]string{"error": "request too large (max " + strconv.Itoa(maxChatBody>>20) + " MiB)"})
				return
			}
			writeJSON(w, 502, map[string]string{"error": "proxy not reachable: " + err.Error()})
		},
	}
	rp.ServeHTTP(w, r)
}

func serveStatic(static http.Handler, w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Content-Security-Policy",
		"default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'")
	static.ServeHTTP(w, r)
}

func (s *Server) events(w http.ResponseWriter, r *http.Request) {
	rc := http.NewResponseController(w)
	ch, cancel := s.app.Subscribe()
	defer cancel()
	h := w.Header()
	h.Set("Content-Type", "text/event-stream")
	h.Set("Cache-Control", "no-store")
	w.WriteHeader(200)
	send := func(v any) bool {
		b, err := json.Marshal(v)
		if err != nil {
			return true
		}
		if _, err := w.Write(append(append([]byte("data: "), b...), '\n', '\n')); err != nil {
			return false
		}
		return rc.Flush() == nil
	}
	if !send(app.Event{Source: "ui", Type: "hello", At: time.Now(), Data: s.app.Status(r.Context(), false)}) {
		return
	}
	ping := time.NewTicker(PingInterval)
	defer ping.Stop()
	for {
		select {
		case <-r.Context().Done():
			return
		case e, ok := <-ch:
			if !ok || !send(e) {
				return
			}
		case <-ping.C:
			if _, err := io.WriteString(w, ": ping\n\n"); err != nil || rc.Flush() != nil {
				return
			}
		}
	}
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	b, err := json.Marshal(v)
	if err != nil {
		status, b = 500, []byte(`{"error":"cannot encode response"}`)
	}
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(status)
	w.Write(append(b, '\n'))
}

// reply writes e (when not nil) with its status, else v with status.
func reply(w http.ResponseWriter, status int, v any, e *app.Error) {
	if e != nil {
		st := e.Status
		if st == 0 {
			st = 500
		}
		writeJSON(w, st, e)
		return
	}
	writeJSON(w, status, v)
}

func readBody(w http.ResponseWriter, r *http.Request) ([]byte, bool) {
	b, err := io.ReadAll(http.MaxBytesReader(w, r.Body, maxBody))
	if err != nil {
		var mb *http.MaxBytesError
		if errors.As(err, &mb) {
			writeJSON(w, 413, map[string]string{"error": "request body too large"})
		} else {
			writeJSON(w, 400, map[string]string{"error": "cannot read body: " + err.Error()})
		}
		return nil, false
	}
	return b, true
}

func readInto(w http.ResponseWriter, r *http.Request, v any) bool {
	b, ok := readBody(w, r)
	if !ok {
		return false
	}
	if len(strings.TrimSpace(string(b))) == 0 {
		return true
	}
	if err := json.Unmarshal(b, v); err != nil {
		writeJSON(w, 400, map[string]string{"error": "invalid JSON body: " + err.Error()})
		return false
	}
	return true
}

func readProfile(w http.ResponseWriter, r *http.Request) (config.Profile, bool) {
	var p config.Profile
	ok := readInto(w, r, &p)
	return p, ok
}

// FaviconICO returns the embedded favicon.ico (the tray icon).
func FaviconICO() []byte {
	b, _ := webFS.ReadFile("web/favicon.ico")
	return b
}

// FaviconActiveICO returns the tray icon shown while a model is served (green dot).
func FaviconActiveICO() []byte {
	b, _ := webFS.ReadFile("web/favicon-active.ico")
	return b
}
