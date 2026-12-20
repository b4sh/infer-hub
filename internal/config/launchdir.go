package config

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"os"
	"path/filepath"
	"strings"
)

// TotalsSuffix is the file Basalt keeps its counters in, next to its launch file
// (<id>.json -> <id>.totals.json).
const TotalsSuffix = totalsStem + ".json"

const totalsStem = ".totals"

// TunerTempBase is the folder for the tuner's per-run probe folders: %TEMP%\infer-hub\<hash of
// the config dir>. One per config dir, so the single-instance rule (one app per config dir)
// means no other app or test uses it while this one runs.
func (s *Store) TunerTempBase() string {
	p, err := filepath.Abs(s.Dir)
	if err != nil {
		p = s.Dir
	}
	sum := sha256.Sum256([]byte(strings.ToLower(filepath.Clean(p))))
	return filepath.Join(os.TempDir(), AppDirName, hex.EncodeToString(sum[:8]))
}

// SweepLaunch removes every entry of the launch folder whose name is not in keep (file names,
// compared case-insensitively). It returns the names removed and the names it could not remove.
// A missing launch folder is not an error. Call it only when no server or tuner runs.
func (s *Store) SweepLaunch(keep []string) (removed, failed []string, err error) {
	es, err := os.ReadDir(s.LaunchDir())
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil, nil
	} else if err != nil {
		return nil, nil, err
	}
	k := make(map[string]bool, len(keep))
	for _, n := range keep {
		k[strings.ToLower(n)] = true
	}
	for _, e := range es {
		if k[strings.ToLower(e.Name())] {
			continue
		}
		if err := os.RemoveAll(filepath.Join(s.LaunchDir(), e.Name())); err != nil {
			failed = append(failed, e.Name())
		} else {
			removed = append(removed, e.Name())
		}
	}
	return removed, failed, nil
}

// removeLaunchFiles removes a profile's launch files of every engine and Basalt's counters.
// Missing files are fine; other errors are ignored (the next sweep retries).
func (s *Store) removeLaunchFiles(id string) {
	for _, ext := range []string{".ini", ".json", ".args", TotalsSuffix} {
		os.Remove(s.LaunchPathExt(id, ext))
	}
}
