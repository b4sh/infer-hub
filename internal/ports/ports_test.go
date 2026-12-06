package ports

import (
	"context"
	"net"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const netstat = "\r\nActive Connections\r\n\r\n" +
	"  Proto  Local Address          Foreign Address        State           PID\r\n" +
	"  TCP    0.0.0.0:135            0.0.0.0:0              LISTENING       2008\r\n" +
	"  TCP    127.0.0.1:8091         0.0.0.0:0              LISTENING       20092\r\n" +
	"  TCP    127.0.0.1:50123        127.0.0.1:8081         ESTABLISHED     777\r\n" +
	"  TCP    [::]:8081              [::]:0                 LISTENING       4242\r\n" +
	"  UDP    0.0.0.0:5353           *:*                                    99\r\n"

func TestParseNetstat(t *testing.T) {
	cases := map[int]int{8091: 20092, 8081: 4242, 135: 2008, 50123: 0, 9: 0, 5353: 0}
	for port, want := range cases {
		if got := ParseNetstat(netstat, port); got != want {
			t.Errorf("port %d: got %d want %d", port, got, want)
		}
	}
}

func TestParseTasklistCSV(t *testing.T) {
	if got := ParseTasklistCSV(`"ninfer-serve.exe","20092","RDP-Tcp#0","1","6,150,088 K"` + "\r\n"); got != "ninfer-serve.exe" {
		t.Fatal(got)
	}
	for _, s := range []string{"INFO: No tasks are running which match the specified criteria.\r\n", "", `"a","b"`} {
		if got := ParseTasklistCSV(s); got != "" {
			t.Errorf("%q: %q", s, got)
		}
	}
}

func listen(t *testing.T, host string) (net.Listener, int) {
	t.Helper()
	l, err := net.Listen("tcp", host+":0")
	if err != nil {
		t.Fatal(err)
	}
	return l, l.Addr().(*net.TCPAddr).Port
}

func TestBusyPortAndOwner(t *testing.T) {
	l, port := listen(t, "127.0.0.1")
	if IsFree(port) {
		t.Fatal("busy port reported free")
	}
	owner, err := FindOwner(context.Background(), port)
	if err != nil {
		t.Fatal(err)
	}
	exe, _ := os.Executable()
	if owner == nil || owner.PID != os.Getpid() || !strings.EqualFold(owner.Image, filepath.Base(exe)) {
		t.Fatalf("owner %+v, want pid %d image %s", owner, os.Getpid(), filepath.Base(exe))
	}
	l.Close()
	if !IsFree(port) {
		t.Fatal("closed port reported busy")
	}
	if owner, err := FindOwner(context.Background(), port); err != nil || owner != nil {
		t.Fatalf("closed port owner: %+v %v", owner, err)
	}
}

func TestWildcardListenerIsBusy(t *testing.T) {
	l, port := listen(t, "0.0.0.0")
	defer l.Close()
	if IsFree(port) {
		t.Fatal("0.0.0.0 listener reported free")
	}
}

func TestIPv6OwnerFound(t *testing.T) {
	l, err := net.Listen("tcp6", "[::1]:0")
	if err != nil {
		t.Skip("no IPv6 loopback")
	}
	defer l.Close()
	port := l.Addr().(*net.TCPAddr).Port
	owner, err := FindOwner(context.Background(), port)
	if err != nil || owner == nil || owner.PID != os.Getpid() {
		t.Fatalf("owner %+v %v", owner, err)
	}
}
