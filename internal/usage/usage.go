// Package usage keeps token counters per profile in usage.json (§3.2): requests, prompt, cached
// and output tokens of the main server's finished requests, and the cost estimate from a
// profile's pricing. Writes are atomic and debounced.
package usage

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"time"

	"infer-hub/internal/config"
)

// Schema is the current version of usage.json (2: energy counters, Stage 38).
const Schema = 2

// DefaultInterval is the longest a counted request waits before it is written.
const DefaultInterval = 5 * time.Second

// Counters are one profile's totals since Since (the first request or energy after creation or
// reset).
type Counters struct {
	Requests     int64 `json:"requests"`
	PromptTokens int64 `json:"promptTokens"`
	CachedTokens int64 `json:"cachedTokens"`
	OutputTokens int64 `json:"outputTokens"`
	// GPU energy (Stage 38): all of it while the server ran, and the part spent on requests;
	// nil until energy was added (a GPU without power never adds any).
	EnergyWh        *float64  `json:"energyWh,omitempty"`
	RequestEnergyWh *float64  `json:"requestEnergyWh,omitempty"`
	Since           time.Time `json:"since"`
	LastAt          time.Time `json:"lastAt"`
}

// AddEnergyTo adds Wh to c's energy counters, making them present.
func (c *Counters) AddEnergyTo(totalWh, requestWh float64) {
	t, r := max(totalWh, 0), max(requestWh, 0)
	if c.EnergyWh != nil {
		t += *c.EnergyWh
	}
	if c.RequestEnergyWh != nil {
		r += *c.RequestEnergyWh
	}
	c.EnergyWh, c.RequestEnergyWh = &t, &r
}

type file struct {
	Schema   int                 `json:"schema"`
	Profiles map[string]Counters `json:"profiles"`
}

// Store holds the counters in memory and writes them to its file. Safe for concurrent use.
type Store struct {
	path     string
	interval time.Duration

	// OnError, when set, gets errors of background (debounced) writes.
	OnError func(error)

	mu     sync.Mutex
	data   map[string]Counters
	dirty  bool
	timer  *time.Timer
	closed bool
	// memOnly: the file on disk could not be used and must be kept (newer schema, read error);
	// counters live in memory only.
	memOnly bool
	writes  int // successful writes, for tests
}

// BadSuffix is appended to an invalid usage file's name when Open moves it aside.
const BadSuffix = ".bad"

// Open loads path (usually <config>/usage.json). A missing file gives an empty store. A file that
// cannot be used gives an empty store and the error (the caller logs it and goes on), and is never
// overwritten: an invalid one is moved to path+BadSuffix first; a newer schema or a read error
// keeps the file and the store counts in memory only (nothing is written). interval <= 0 means
// DefaultInterval.
func Open(path string, interval time.Duration) (*Store, error) {
	if interval <= 0 {
		interval = DefaultInterval
	}
	s := &Store{path: path, interval: interval, data: map[string]Counters{}}
	name := filepath.Base(path)
	b, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return s, nil
	}
	if err != nil {
		s.memOnly = true
		return s, fmt.Errorf("usage: %w; counting in memory only, %s is not written", err, name)
	}
	var f file
	if err := json.Unmarshal(bytes.TrimPrefix(b, []byte("\xef\xbb\xbf")), &f); err != nil {
		if rerr := os.Rename(path, path+BadSuffix); rerr != nil {
			s.memOnly = true
			return s, fmt.Errorf("usage: %s is not valid: %w; it cannot be moved aside (%v), counting in memory only", name, err, rerr)
		}
		return s, fmt.Errorf("usage: %s is not valid: %w; moved to %s, counting starts empty", name, err, name+BadSuffix)
	}
	if f.Schema > Schema {
		s.memOnly = true
		return s, fmt.Errorf("usage: %s has schema %d, newer than supported %d; counting in memory only, the file is not written", name, f.Schema, Schema)
	}
	for id, c := range f.Profiles {
		s.data[id] = c
	}
	return s, nil
}

// Add counts one finished request for a profile. Negative numbers count as 0 and cached is at
// most prompt. The write happens within the store's interval (or at Flush / Close).
func (s *Store) Add(id string, prompt, cached, output int, at time.Time) {
	if id == "" {
		return
	}
	p, c, o := max(int64(prompt), 0), max(int64(cached), 0), max(int64(output), 0)
	c = min(c, p)
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return
	}
	v := s.data[id]
	if v.Since.IsZero() {
		v.Since = at
	}
	v.Requests++
	v.PromptTokens += p
	v.CachedTokens += c
	v.OutputTokens += o
	v.LastAt = at
	s.data[id] = v
	s.dirty = true
	if s.timer == nil {
		s.timer = time.AfterFunc(s.interval, s.flushFromTimer)
	}
}

// AddEnergy adds GPU energy (Wh, negative counts as 0) to a profile; written like Add.
func (s *Store) AddEnergy(id string, totalWh, requestWh float64, at time.Time) {
	if id == "" {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return
	}
	v := s.data[id]
	if v.Since.IsZero() {
		v.Since = at
	}
	v.AddEnergyTo(totalWh, requestWh)
	s.data[id] = v
	s.dirty = true
	if s.timer == nil {
		s.timer = time.AfterFunc(s.interval, s.flushFromTimer)
	}
}

// Get returns a profile's counters (false when it has none).
func (s *Store) Get(id string) (Counters, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	c, ok := s.data[id]
	return c, ok
}

// All returns a copy of all counters by profile id.
func (s *Store) All() map[string]Counters {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make(map[string]Counters, len(s.data))
	for id, c := range s.data {
		out[id] = c
	}
	return out
}

// Reset clears a profile's counters and writes the file at once.
func (s *Store) Reset(id string) error { return s.remove(id) }

// Delete removes a deleted profile's counters and writes the file at once.
func (s *Store) Delete(id string) error { return s.remove(id) }

func (s *Store) remove(id string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.data[id]; !ok {
		return nil
	}
	delete(s.data, id)
	s.dirty = true
	return s.flushLocked()
}

// Flush writes pending changes now.
func (s *Store) Flush() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.flushLocked()
}

// Close flushes and stops counting (later Adds are ignored).
func (s *Store) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	err := s.flushLocked()
	s.closed = true
	return err
}

func (s *Store) flushFromTimer() {
	s.mu.Lock()
	s.timer = nil
	err := s.flushLocked()
	onErr := s.OnError
	s.mu.Unlock()
	if err != nil && onErr != nil {
		onErr(err)
	}
}

func (s *Store) flushLocked() error {
	if s.timer != nil {
		s.timer.Stop()
		s.timer = nil
	}
	if !s.dirty || s.memOnly {
		return nil
	}
	b, err := json.MarshalIndent(file{Schema: Schema, Profiles: s.data}, "", "  ")
	if err != nil {
		return err
	}
	if err := config.WriteFileAtomic(s.path, append(b, '\n')); err != nil {
		return fmt.Errorf("usage: %w", err)
	}
	s.dirty = false
	s.writes++
	return nil
}

// Cost is the estimated USD cost of c at pricing p (§3.2); false when p is nil.
func Cost(c Counters, p *config.Pricing) (float64, bool) {
	if p == nil {
		return 0, false
	}
	cachedPrice := p.InPerMTok
	if p.CachedInPerMTok != nil {
		cachedPrice = *p.CachedInPerMTok
	}
	uncached := float64(c.PromptTokens - c.CachedTokens)
	return (uncached*p.InPerMTok + float64(c.CachedTokens)*cachedPrice + float64(c.OutputTokens)*p.OutPerMTok) / 1e6, true
}
