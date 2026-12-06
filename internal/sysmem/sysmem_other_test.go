//go:build !windows

package sysmem

import (
	"errors"
	"testing"
)

func TestHostUnsupported(t *testing.T) {
	if _, err := Host(); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("err = %v, want ErrUnsupported", err)
	}
}

func TestTreeWorkingSetUnsupported(t *testing.T) {
	if _, err := TreeWorkingSet(1); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("err = %v, want ErrUnsupported", err)
	}
}
