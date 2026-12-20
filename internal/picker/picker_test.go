package picker

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"
)

func TestStartDir(t *testing.T) {
	dir := t.TempDir()
	file := filepath.Join(dir, "basalt.exe")
	if err := os.WriteFile(file, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	for in, want := range map[string]string{
		"":                                    "",
		"   ":                                 "",
		"relative":                            "",
		dir:                                   dir,
		file:                                  dir,
		`"` + file + `"`:                      dir,
		` "` + dir + `" `:                     dir,
		filepath.Join(dir, "no", "such", "x"): dir,
	} {
		if got := startDir(in); got != want {
			t.Errorf("startDir(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestKinds(t *testing.T) {
	for k, file := range map[Kind]string{Models: "", Ninfer: "ninfer-serve.exe", Basalt: "basalt.exe", Python: "python.exe", Llama: "llama-server.exe"} {
		if !k.Valid() || specs[k].file != file || specs[k].title == "" {
			t.Errorf("%s: %+v", k, specs[k])
		}
	}
	if Kind("other").Valid() || Kind("").Valid() {
		t.Error("unknown kind is valid")
	}
	if _, err := Pick(context.Background(), Request{Kind: "other"}); err == nil {
		t.Error("unknown kind: no error")
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := Pick(ctx, Request{Kind: Models}); !errors.Is(err, ErrCancelled) {
		t.Errorf("ended context: %v", err)
	}
}
