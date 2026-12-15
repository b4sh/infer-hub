package app

import (
	"bytes"
	"encoding/json"

	"infer-hub/internal/autostart"
)

// startWithWindowsKey is the settings patch field for the Run value; it is not in settings.json.
const startWithWindowsKey = "startWithWindows"

// splitStartWithWindows takes startWithWindows out of a settings patch.
func splitStartWithWindows(patch []byte) (rest []byte, want *bool, e *Error) {
	var m map[string]json.RawMessage
	if err := json.Unmarshal(patch, &m); err != nil || m == nil {
		return patch, nil, nil // the settings decoder reports it
	}
	raw, ok := m[startWithWindowsKey]
	if !ok {
		return patch, nil, nil
	}
	var on bool
	if string(bytes.TrimSpace(raw)) == "null" || json.Unmarshal(raw, &on) != nil {
		return nil, nil, errf(400, KindInvalid, "invalid settings: startWithWindows must be true or false")
	}
	delete(m, startWithWindowsKey)
	rest, _ = json.Marshal(m)
	return rest, &on, nil
}

// fillStartWithWindows adds the state of the Run value to a settings result.
func (a *App) fillStartWithWindows(res *SettingsResult) {
	if a.opt.Autostart == nil {
		return
	}
	cmd, ok, err := a.opt.Autostart.Get()
	if err != nil {
		return
	}
	res.StartWithWindows = ok
	res.StartWithWindowsCommand = cmd
	res.StartWithWindowsOther = ok && !autostart.SameExe(cmd, autostart.Exe(a.opt.AutostartCommand))
}

// SettingsView is what GET /api/settings returns.
func (a *App) SettingsView() SettingsResult {
	res := SettingsResult{Settings: a.Settings(), Setup: a.SetupState()}
	a.fillStartWithWindows(&res)
	return res
}

// applyStartWithWindows writes (on: this program's command) or deletes the Run value. It returns
// a function that puts the previous value back.
func (a *App) applyStartWithWindows(on bool) (undo func(), e *Error) {
	noop := func() {}
	st := a.opt.Autostart
	if st == nil {
		if on {
			return noop, errf(400, KindInvalid, "start with Windows is not available")
		}
		return noop, nil
	}
	prev, had, err := st.Get()
	if err != nil {
		return noop, errf(500, "", "start with Windows: %v", err)
	}
	undo = func() {
		if had {
			st.Set(prev)
		} else {
			st.Delete()
		}
	}
	switch {
	case on && (!had || prev != a.opt.AutostartCommand):
		err = st.Set(a.opt.AutostartCommand)
	case !on && had:
		err = st.Delete()
	default:
		return noop, nil
	}
	if err != nil {
		return noop, errf(500, "", "start with Windows: %v", err)
	}
	return undo, nil
}
