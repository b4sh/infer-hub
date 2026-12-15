package tray

import (
	"os"
	"reflect"
	"strings"
	"testing"
	"time"
)

func labels(items []Item) []string {
	var out []string
	for _, it := range items {
		l := it.Label
		if it.Separator {
			l = "-"
		}
		if it.Checked {
			l += " [x]"
		}
		if it.Disabled {
			l += " (off)"
		}
		out = append(out, l)
	}
	return out
}

func TestMenuModel(t *testing.T) {
	tail := []string{"-", "Open log", "Open config folder", "-", "Quit"}
	got := labels(MenuModel([]Profile{{ID: "a", Name: "A"}}, ""))
	want := append([]string{"Open UI", "-", "No favorite profiles (off)"}, tail...)
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("no favorites: %q", got)
	}
	ps := []Profile{{ID: "b", Name: "B", Favorite: true}, {ID: "x", Name: "X"}, {ID: "a", Favorite: true}}
	items := MenuModel(ps, "")
	if got := labels(items); !reflect.DeepEqual(got, append([]string{"Open UI", "-", "Start B", "Start a"}, tail...)) {
		t.Fatalf("favorites: %q", got)
	}
	if !items[0].Default || items[0].Action.Kind != OpenUI || items[2].Action != (Action{Start, "b"}) {
		t.Fatalf("actions: %+v", items)
	}
	items = MenuModel(ps, "a")
	if got := labels(items); !reflect.DeepEqual(got, append([]string{"Open UI", "-", "Start B", "Stop a [x]"}, tail...)) {
		t.Fatalf("running favorite: %q", got)
	}
	if items[3].Action != (Action{Stop, "a"}) || items[len(items)-1].Action.Kind != Quit {
		t.Fatalf("actions: %+v", items)
	}
	// a running non-favorite is not listed; favorites still offer Start (switch)
	if got := labels(MenuModel(ps, "x")); !reflect.DeepEqual(got, append([]string{"Open UI", "-", "Start B", "Start a"}, tail...)) {
		t.Fatalf("running non-favorite: %q", got)
	}
}

func TestTooltip(t *testing.T) {
	if s := Tooltip("", ""); s != "infer-hub – idle" {
		t.Fatal(s)
	}
	if s := Tooltip("Qwen", "ready"); s != "infer-hub – Qwen: ready" {
		t.Fatal(s)
	}
	if s := []rune(Tooltip(strings.Repeat("x", 300), "ready")); len(s) != 127 || s[126] != '…' {
		t.Fatal(len(s))
	}
}

func readIcon(t *testing.T) []byte { return readFile(t, "../ui/web/favicon.ico") }

func readFile(t *testing.T, name string) []byte {
	b, err := os.ReadFile(name)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func TestLoadIcon(t *testing.T) {
	for _, f := range []string{"../ui/web/favicon.ico", "../ui/web/favicon-active.ico"} {
		if h := loadIcon(readFile(t, f)); h == 0 {
			t.Fatal("no icon handle:", f)
		} else {
			pDestroyIcon.Call(h)
		}
	}
	if loadIcon(nil) != 0 || loadIcon([]byte{0, 0, 1, 0, 1, 0}) != 0 {
		t.Fatal("bad ico accepted")
	}
}

// TestRealIcon adds and removes a real notification icon (skipped without a taskbar).
func TestRealIcon(t *testing.T) {
	tr, err := New(Options{Icon: readIcon(t), ActiveIcon: readFile(t, "../ui/web/favicon-active.ico"), Tooltip: "infer-hub test"})
	if err != nil {
		t.Skip("no notification area:", err)
	}
	if tr.iconActive == 0 {
		t.Fatal("active icon not loaded")
	}
	tr.SetTooltip(Tooltip("p", "ready"))
	tr.SetActive(true)
	tr.SetActive(false)
	if _, err := New(Options{}); err == nil {
		t.Fatal("second tray accepted")
	}
	tr.Close()
	select {
	case <-tr.Done():
	case <-time.After(5 * time.Second):
		t.Fatal("message loop did not end")
	}
	tr2, err := New(Options{Icon: readIcon(t)})
	if err != nil {
		t.Fatal("new tray after close:", err)
	}
	tr2.Close()
	<-tr2.Done()
}
