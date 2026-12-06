package main

import (
	"bytes"
	"io"
	"os"
)

// logKeep is how much of the previous log openLog keeps (SPEC §2.1).
const logKeep = 1 << 20

// openLog opens path for appending after cutting it (when possible) to its last keep bytes, starting at a line
// boundary.
func openLog(path string, keep int64) (*os.File, error) {
	trimLog(path, keep) // best effort: a log that cannot be trimmed is still appended to
	return os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
}

func trimLog(path string, keep int64) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	info, err := f.Stat()
	if err != nil || info.Size() <= keep {
		f.Close()
		return err
	}
	if _, err := f.Seek(info.Size()-keep, io.SeekStart); err != nil {
		f.Close()
		return err
	}
	tail, err := io.ReadAll(f)
	f.Close()
	if err != nil {
		return err
	}
	if i := bytes.IndexByte(tail, '\n'); i >= 0 {
		tail = tail[i+1:]
	} else {
		tail = nil
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, tail, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}
