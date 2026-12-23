package app

import (
	"context"
	"errors"
	"strings"
	"time"

	"infer-hub/internal/config"
	"infer-hub/internal/engine"
	"infer-hub/internal/gpu"
	"infer-hub/internal/tuner"
)

// SrcTuner is the event source of the parameter assistant; types are tuner.Ev*, Data tuner.Event.
const SrcTuner = "tuner"

// TunerRequest starts a tuning of a profile.
type TunerRequest struct {
	ProfileID string `json:"profileId"`
	tuner.Options
}

// TunerError is the failure of the last run.
type TunerError struct {
	Kind    string `json:"kind"`
	Message string `json:"message"`
}

// TunerState is the current or last run.
type TunerState struct {
	Running    bool          `json:"running"`
	ProfileID  string        `json:"profileId,omitempty"`
	Options    tuner.Options `json:"options"`
	Phase      string        `json:"phase,omitempty"`   // probe | bench | done | failed
	Context    int           `json:"context,omitempty"` // context of the running probe / bench
	Probes     []tuner.Probe `json:"probes"`
	Bench      []float64     `json:"bench"`            // decode tok/s of finished bench requests
	Result     *tuner.Result `json:"result,omitempty"` // final, or partial after a failure
	Error      *TunerError   `json:"error,omitempty"`
	StartedAt  *time.Time    `json:"startedAt,omitempty"`
	FinishedAt *time.Time    `json:"finishedAt,omitempty"`
	Saved      string        `json:"saved,omitempty"` // id of the profile saved from the result
}

type tunerRun struct {
	state  TunerState
	base   config.Profile // the profile as it was tuned
	cancel context.CancelFunc
	done   chan struct{}
}

func (a *App) gpus(ctx context.Context) ([]gpu.GPU, error) {
	if a.opt.GPUs != nil {
		return a.opt.GPUs(ctx)
	}
	return gpu.List(ctx, "")
}

// GPUs lists the GPUs (nvidia-smi).
func (a *App) GPUs(ctx context.Context) ([]gpu.GPU, *Error) {
	gs, err := a.gpus(ctx)
	if err != nil {
		return nil, errf(503, "no-gpu", "%v", err)
	}
	return gs, nil
}

func (a *App) tunerRunning() bool {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.tuner != nil && a.tuner.state.Running
}

// TunerStatus returns the current or last run (zero state when none).
func (a *App) TunerStatus() TunerState {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.tuner == nil {
		return TunerState{Probes: []tuner.Probe{}, Bench: []float64{}}
	}
	s := a.tuner.state
	s.Probes = append([]tuner.Probe{}, s.Probes...)
	s.Bench = append([]float64{}, s.Bench...)
	return s
}

// StartTuner runs the parameter assistant in the background (never while the server runs).
// Progress and the outcome arrive as events (source "tuner") and in TunerStatus.
func (a *App) StartTuner(req TunerRequest) (*TunerState, *Error) {
	a.opMu.Lock()
	defer a.opMu.Unlock()
	if e := a.requireSetup(); e != nil {
		return nil, e
	}
	if a.serverBusy() {
		return nil, errf(409, KindConflict, "stop the server before running the parameter assistant")
	}
	if a.tunerRunning() {
		return nil, errf(409, KindConflict, "the parameter assistant is already running")
	}
	if req.ProfileID == "" {
		return nil, errf(400, KindInvalid, "profileId is required")
	}
	pv, e := a.Profile(req.ProfileID)
	if e != nil {
		return nil, e
	}
	eng := engine.ForProfile(&pv.Profile)
	pv.Options = eng.NormalizeOptions(pv.Options)
	st := a.Settings()
	if !pv.ModelExists {
		return nil, errf(409, KindNoModel, "model file not found: %s", pv.ModelPath(st.ModelsDir))
	}
	info := eng.TuneInfo(&pv.Profile, st.ModelsDir)
	if info.Why != "" {
		return nil, errf(400, KindInvalid, "the parameter assistant does not work with this model: %s", info.Why)
	}
	opts, err := req.Options.Normalize()
	if err != nil {
		return nil, errf(400, KindInvalid, "%v", err)
	}
	if opts.Target == tuner.TargetFast && opts.Spec == "" && !info.Drafter {
		return nil, errf(400, KindInvalid, "%s", strings.TrimSpace("target fast: no drafter to use for this model. "+info.Note))
	}
	if opts.MaxContext == 0 && eng.ExtendsContext(pv.Options) {
		return nil, errf(400, KindInvalid, "the profile scales RoPE (rope-* / yarn-* options): set a maximum context cap, the training context is not an upper bound")
	}
	if _, _, err := tuner.Plan(&pv.Profile, st.ModelsDir, opts); err != nil {
		return nil, errf(400, KindInvalid, "%v", err)
	}
	cmd, prepare, e := a.engineCommand(eng, st)
	if e != nil {
		return nil, e
	}
	ctx, cancel := context.WithCancel(context.Background())
	now := time.Now()
	run := &tunerRun{base: pv.Profile, cancel: cancel, done: make(chan struct{}),
		state: TunerState{Running: true, ProfileID: req.ProfileID, Options: opts, Phase: "probe",
			Probes: []tuner.Probe{}, Bench: []float64{}, StartedAt: &now}}
	a.mu.Lock()
	if a.closed {
		a.mu.Unlock()
		cancel()
		return nil, errf(409, KindConflict, "shutting down")
	}
	a.tuner = run
	a.mu.Unlock()

	cfg := tuner.Config{ServeExe: cmd.Exe, Python: cmd.Python, Prepare: prepare, ModelsDir: st.ModelsDir, TempBase: a.store.TunerTempBase(),
		Env: a.opt.ServeEnv, Timeout: time.Duration(st.StartupTimeoutSec) * time.Second, Version: a.opt.Version,
		KillGrace: a.opt.KillGrace, GPUs: a.gpus, OnEvent: func(e tuner.Event) { a.onTunerEvent(run, e) }}
	go func() {
		defer close(run.done)
		defer cancel()
		res, err := tuner.Run(ctx, cfg, pv.Profile, opts)
		end := time.Now()
		a.mu.Lock()
		s := &run.state
		s.Running, s.FinishedAt, s.Context = false, &end, 0
		if err != nil {
			s.Phase = "failed"
			var te *tuner.Error
			if errors.As(err, &te) {
				s.Error = &TunerError{Kind: te.Kind, Message: te.Message}
				s.Result = te.Partial
			} else {
				s.Error = &TunerError{Kind: "error", Message: err.Error()}
			}
		} else {
			s.Phase, s.Result = "done", res
		}
		a.mu.Unlock()
	}()
	s := a.TunerStatus()
	return &s, nil
}

func (a *App) onTunerEvent(run *tunerRun, e tuner.Event) {
	a.mu.Lock()
	s := &run.state
	switch e.Type {
	case tuner.EvProbeStart:
		s.Phase, s.Context = "probe", e.Context
	case tuner.EvProbe:
		if e.Probe != nil {
			s.Probes = append(s.Probes, *e.Probe)
		}
	case tuner.EvBenchStart:
		s.Phase, s.Context = "bench", e.Context
	case tuner.EvBench:
		s.Bench = append(s.Bench, e.DecodeTokS)
	}
	a.mu.Unlock()
	a.emit(SrcTuner, e.Type, e)
}

// CancelTuner stops a running tuning and waits until its probe is gone.
func (a *App) CancelTuner() TunerState {
	a.mu.Lock()
	run := a.tuner
	a.mu.Unlock()
	if run != nil {
		run.cancel()
		<-run.done
	}
	return a.TunerStatus()
}

// SaveTunerProfile stores the last successful result as a new profile (source "tuner").
func (a *App) SaveTunerProfile(id, name string) (*ProfileView, *Error) {
	a.mu.Lock()
	run := a.tuner
	var res *tuner.Result
	var base config.Profile
	if run != nil && !run.state.Running && run.state.Error == nil {
		res, base = run.state.Result, run.base
	}
	a.mu.Unlock()
	if res == nil {
		return nil, errf(409, KindConflict, "no finished tuning result to save")
	}
	if id == "" {
		return nil, errf(400, KindInvalid, "id is required")
	}
	pv, e := a.CreateProfile(tuner.ProfileFromResult(base, res, id, name))
	if e != nil {
		return nil, e
	}
	a.mu.Lock()
	if a.tuner == run {
		run.state.Saved = id
	}
	a.mu.Unlock()
	return pv, nil
}
