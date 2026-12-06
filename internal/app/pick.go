package app

import (
	"context"
	"errors"

	"infer-hub/internal/picker"
)

// PickResult is the answer of PickPath: the chosen path, or Cancelled.
type PickResult struct {
	Path      string `json:"path,omitempty"`
	Cancelled bool   `json:"cancelled,omitempty"`
}

// PickPath shows the native folder / file dialog for a Settings path (§5) and waits for it; the
// end of ctx closes it. Nothing is stored. One dialog at a time.
func (a *App) PickPath(ctx context.Context, kind, start string) (*PickResult, *Error) {
	k := picker.Kind(kind)
	if !k.Valid() {
		return nil, errf(400, KindInvalid, "unknown kind %q", kind)
	}
	if !a.picking.CompareAndSwap(false, true) {
		return nil, errf(409, KindConflict, "a file dialog is already open")
	}
	defer a.picking.Store(false)
	pick := a.opt.Pick
	if pick == nil {
		pick = picker.Pick
	}
	p, err := pick(ctx, picker.Request{Kind: k, Start: start})
	switch {
	case errors.Is(err, picker.ErrCancelled):
		return &PickResult{Cancelled: true}, nil
	case errors.Is(err, picker.ErrUnsupported):
		return nil, errf(501, "", "%v", err)
	case err != nil:
		return nil, errf(500, "", "%v", err)
	}
	return &PickResult{Path: p}, nil
}
