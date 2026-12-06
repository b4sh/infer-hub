//go:build !windows

package picker

import "context"

func show(context.Context, spec, string) (string, error) { return "", ErrUnsupported }
