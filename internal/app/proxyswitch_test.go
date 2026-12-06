package app

import (
	"context"
	"encoding/json"
	"net"
	"testing"

	"infer-hub/internal/ports"
	"infer-hub/internal/supervisor"
	"infer-hub/internal/testsrv"
)

func (e *env) update(t *testing.T, patch map[string]any) ProxyStatus {
	t.Helper()
	b, _ := json.Marshal(patch)
	if _, err := e.app.UpdateSettings(context.Background(), b); err != nil {
		t.Fatal(err)
	}
	return e.app.Status(context.Background(), false).Proxy
}

// Stage 28.3: autostartProxy is the proxy's on/off switch.
func TestProxySwitch(t *testing.T) {
	e := newEnv(t, true)
	port := e.app.Settings().ProxyPort
	if st := e.update(t, map[string]any{"autostartProxy": false}); st.Listening || st.Error != "" || !ports.IsFree(port) {
		t.Fatalf("off: %+v", st)
	}
	// a port change does not start it
	port2 := testsrv.FreePort(t)
	if st := e.update(t, map[string]any{"proxyPort": port2}); st.Listening || !ports.IsFree(port2) {
		t.Fatalf("port change while off: %+v", st)
	}
	// nor does a server start
	if err := e.app.StartServer("m-default"); err != nil {
		t.Fatal(err)
	}
	e.waitState(t, supervisor.Ready)
	if e.app.Status(context.Background(), false).Proxy.Listening || !ports.IsFree(port2) {
		t.Fatal("a server start turned the proxy on")
	}
	// the switch works while the server runs
	if st := e.update(t, map[string]any{"autostartProxy": true}); !st.Listening || st.Port != port2 || ports.IsFree(port2) {
		t.Fatalf("on: %+v", st)
	}
	e.update(t, map[string]any{"autostartProxy": false})
	e.app.Shutdown()

	// nor does an app start
	a, err := New(Options{Store: e.store, ServeEnv: testsrv.Env()})
	if err != nil {
		t.Fatal(err)
	}
	defer a.Shutdown()
	a.Init(context.Background())
	if a.Status(context.Background(), false).Proxy.Listening || !ports.IsFree(port2) {
		t.Fatal("an app start turned the proxy on")
	}
}

func TestProxySwitchOffClearsListenError(t *testing.T) {
	e := newEnv(t, true)
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	if st := e.update(t, map[string]any{"proxyPort": ln.Addr().(*net.TCPAddr).Port}); st.Error == "" {
		t.Fatalf("no listen error: %+v", st)
	}
	if st := e.update(t, map[string]any{"autostartProxy": false}); st.Error != "" || st.Listening {
		t.Fatalf("%+v", st)
	}
}
