package memopts

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
)

// The manifest area of format version 4 (Stage 42, read from a real file; little endian): u32
// number of sections, 12 more bytes, then per section u32 id, u32 flag, u64 offset, u64 length
// (offsets from the start of the area).
const (
	area4Head    = 16
	section4Size = 24
	object4Size  = 48

	section4Names    = 1 // NUL-separated names
	section4Objects  = 3 // 48 bytes each: u32 name offset at 0, u64 data offset at 24, u64 size at 32
	section4Manifest = 9 // JSON: components, metadata, provenance

	data4Align = 4096 // data offsets count from the end of the area rounded up to this
)

// area4 is what the runner reads of a version 4 manifest area.
type area4 struct {
	manifest, names, objects []byte
}

func align4(n int64) int64 { return (n + data4Align - 1) / data4Align * data4Align }

func readArea4(b []byte) (*area4, error) {
	if len(b) < area4Head {
		return nil, errors.New("manifest area is too short")
	}
	n := uint64(binary.LittleEndian.Uint32(b))
	if n > uint64(len(b)-area4Head)/section4Size {
		return nil, fmt.Errorf("manifest area is too short for %d sections", n)
	}
	a := &area4{}
	for i := range int(n) {
		s := b[area4Head+i*section4Size:]
		id, off, size := binary.LittleEndian.Uint32(s), binary.LittleEndian.Uint64(s[8:]), binary.LittleEndian.Uint64(s[16:])
		if off > uint64(len(b)) || size > uint64(len(b))-off {
			return nil, fmt.Errorf("manifest section %d is outside the manifest area", id)
		}
		data := b[off : off+size]
		switch id {
		case section4Names:
			a.names = data
		case section4Objects:
			a.objects = data
		case section4Manifest:
			a.manifest = data
		}
	}
	if len(a.manifest) == 0 {
		return nil, errors.New("manifest area has no manifest section")
	}
	return a, nil
}

// object is the place of a named object's data; size 0 when there is none.
func (a *area4) object(name string) (offset, size int64) {
	for o := a.objects; len(o) >= object4Size; o = o[object4Size:] {
		at := binary.LittleEndian.Uint32(o)
		if uint64(at) >= uint64(len(a.names)) || !bytes.HasPrefix(a.names[at:], []byte(name+"\x00")) {
			continue
		}
		off, n := binary.LittleEndian.Uint64(o[24:]), binary.LittleEndian.Uint64(o[32:])
		if off > math.MaxInt64 || n > math.MaxInt64 {
			return 0, 0
		}
		return int64(off), int64(n)
	}
	return 0, 0
}
