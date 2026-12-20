// Package picker shows the system's "choose a folder / file" dialog for the Settings paths: a
// web page cannot read full local paths, so the app opens the dialog itself.
package picker

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
)

var (
	// ErrCancelled: the user closed the dialog, or ctx ended.
	ErrCancelled = errors.New("cancelled")
	// ErrUnsupported: no native dialog on this system.
	ErrUnsupported = errors.New("the file dialog is not supported on this system")
)

// Kind names what is chosen.
type Kind string

const (
	Models Kind = "models"
	Ninfer Kind = "ninfer"
	Basalt Kind = "basalt"
	Python Kind = "python"
	Llama  Kind = "llama"
)

type spec struct {
	title string
	file  string // the expected file, also the dialog's filter; "" = a folder is chosen
}

var specs = map[Kind]spec{
	Models: {title: "Choose the models directory"},
	Ninfer: {title: "Choose ninfer-serve.exe", file: "ninfer-serve.exe"},
	Basalt: {title: "Choose basalt.exe", file: "basalt.exe"},
	Python: {title: "Choose python.exe", file: "python.exe"},
	Llama:  {title: "Choose llama-server.exe", file: "llama-server.exe"},
}

// Valid tells whether k is a known kind.
func (k Kind) Valid() bool { _, ok := specs[k]; return ok }

// Request is one dialog. Start is the field's current value; the dialog opens in its folder.
type Request struct {
	Kind  Kind
	Start string
}

// Pick shows the dialog and blocks until a path is chosen, it is cancelled (ErrCancelled) or
// ctx ends (the dialog is closed, ErrCancelled).
func Pick(ctx context.Context, r Request) (string, error) {
	sp, ok := specs[r.Kind]
	if !ok {
		return "", errors.New("unknown kind " + string(r.Kind))
	}
	if ctx.Err() != nil {
		return "", ErrCancelled
	}
	return show(ctx, sp, startDir(r.Start))
}

// startDir is the folder a dialog opens in for a field's value: the folder itself, the folder of
// a file, else the nearest existing parent; "" (the system's choice) when there is none.
func startDir(value string) string {
	p := strings.TrimSpace(strings.Trim(strings.TrimSpace(value), `"`))
	if p == "" || !filepath.IsAbs(p) {
		return ""
	}
	for p = filepath.Clean(p); ; {
		if info, err := os.Stat(p); err == nil && info.IsDir() {
			return p
		}
		up := filepath.Dir(p)
		if up == p {
			return ""
		}
		p = up
	}
}
