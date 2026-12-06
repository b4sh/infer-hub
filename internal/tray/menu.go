// Package tray shows the notification-area icon and its menu (SPEC §2.1) through Win32 calls
// (syscall only). MenuModel is the pure part: which items the menu has.
package tray

import "fmt"

// Kind is what a menu item does.
type Kind int

const (
	None Kind = iota
	OpenUI
	Start
	Stop
	OpenLog
	OpenConfig
	Quit
)

// Action is a menu command.
type Action struct {
	Kind      Kind
	ProfileID string
}

// Item is one menu entry.
type Item struct {
	Label     string
	Separator bool
	Default   bool // bold, also the left-click action
	Checked   bool
	Disabled  bool
	Action    Action
}

// Profile is the part of a profile the menu needs, in list order.
type Profile struct {
	ID, Name string
	Favorite bool
}

// MenuModel builds the menu: Open UI, favorite profiles (Start, or Stop for the one that is
// running), Open log / config folder, Quit. running is the id of the profile whose server is
// starting or ready ("" = none).
func MenuModel(profiles []Profile, running string) []Item {
	items := []Item{{Label: "Open UI", Default: true, Action: Action{Kind: OpenUI}}, {Separator: true}}
	n := 0
	for _, p := range profiles {
		if !p.Favorite {
			continue
		}
		n++
		name := p.Name
		if name == "" {
			name = p.ID
		}
		if p.ID == running {
			items = append(items, Item{Label: "Stop " + name, Checked: true, Action: Action{Kind: Stop, ProfileID: p.ID}})
		} else {
			items = append(items, Item{Label: "Start " + name, Action: Action{Kind: Start, ProfileID: p.ID}})
		}
	}
	if n == 0 {
		items = append(items, Item{Label: "No favorite profiles", Disabled: true})
	}
	return append(items,
		Item{Separator: true},
		Item{Label: "Open log", Action: Action{Kind: OpenLog}},
		Item{Label: "Open config folder", Action: Action{Kind: OpenConfig}},
		Item{Separator: true},
		Item{Label: "Quit", Action: Action{Kind: Quit}},
	)
}

// Tooltip is the icon's hover text (at most 127 characters).
func Tooltip(profileName, state string) string {
	s := "infer-hub – idle"
	if profileName != "" {
		s = fmt.Sprintf("infer-hub – %s: %s", profileName, state)
	}
	r := []rune(s)
	if len(r) > 127 {
		r = append(r[:126], '…')
	}
	return string(r)
}
