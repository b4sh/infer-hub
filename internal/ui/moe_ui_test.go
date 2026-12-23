package ui

import (
	"strings"
	"testing"
)

// Stage 39.3, 39.6: the page shows the MoE / dense badge in the Engine head and on the profile
// cards, and picks the Expert cache hit tile by the run's moe (chatlib.js; the logic is tested
// in chatlib.test.js).
func TestMoEPageStrings(t *testing.T) {
	e := newEnv(t, true)
	js := string(e.do(t, "GET", "/app.js", "").body)
	for _, s := range []string{
		`if (h.moe) out.push(moeBadge(h.moe))`, "    moeBadge(ChatLib.moeLabel(p.moe)),",
		`el("span", { class: "badge", textContent: label`,
		"Mixture-of-experts model (from the model file)", "Dense model (from the model file)",
	} {
		if !strings.Contains(js, s) {
			t.Errorf("app.js has no %q", s)
		}
	}
	lib := string(e.do(t, "GET", "/chatlib.js", "").body)
	for _, s := range []string{
		`return moe === true ? "MoE" : moe === false ? "dense" : ""`, "moe: moeLabel(r.moe),",
		`const hit = basalt && (r.moe === true || (r.moe == null && r.lastExpertHitPct != null))`,
		`hit && "t-hit"`,
	} {
		if !strings.Contains(lib, s) {
			t.Errorf("chatlib.js has no %q", s)
		}
	}
}
