package launch

import (
	"encoding/json"
	"fmt"
	"math"
	"regexp"
	"strconv"
	"strings"
)

var nameRE = regexp.MustCompile(`^[a-z0-9][a-z0-9-]*$`)

// ValidName reports whether a normalized option name can be written to a launch file.
func ValidName(name string) bool { return nameRE.MatchString(name) }

// NormalizeName is §3.6's name normalization (Basalt's own rule): trimmed, lower case, `_` → `-`,
// leading `--` off.
func NormalizeName(k string) string {
	k = strings.ToLower(strings.TrimSpace(k))
	k = strings.ReplaceAll(k, "_", "-")
	return strings.TrimPrefix(k, "--")
}

// Rules are an engine's part of the option checks of §3.6.
type Rules struct {
	// Key splits a name as written into the normalized name the profile stores and the bare
	// option name in it (they differ for Basalt's section prefixes); nil: NormalizeName for both.
	Key func(raw string) (key, name string)
	// Reserved says why a bare name may not be set.
	Reserved func(name string) (why string, ok bool)
	// Value returns an error for a value the launch file cannot hold.
	Value func(v any) error
}

func (r Rules) key(raw string) (key, name string) {
	if r.Key != nil {
		return r.Key(raw)
	}
	k := NormalizeName(raw)
	return k, k
}

// Check returns the options under their normalized names, and the errors of §3.6 (a save or
// start is refused): malformed or reserved names, values that cannot be written, an option given
// twice. Options with an error are left out of the map.
func (r Rules) Check(opts map[string]any) (map[string]any, []string) {
	out := make(map[string]any, len(opts))
	from := map[string]string{} // bare name -> the name as written
	var probs []string
	for _, raw := range sortedKeys(opts) {
		k, name := r.key(raw)
		if !ValidName(name) {
			probs = append(probs, fmt.Sprintf("invalid option name %q", raw))
			continue
		}
		if why, ok := r.Reserved(name); ok {
			probs = append(probs, fmt.Sprintf("option %q %s", name, why))
			continue
		}
		if prev, dup := from[name]; dup {
			probs = append(probs, fmt.Sprintf("options %q and %q are the same option %q", prev, raw, name))
			continue
		}
		from[name] = raw
		if err := r.Value(opts[raw]); err != nil {
			probs = append(probs, k+" "+err.Error())
			continue
		}
		out[k] = opts[raw]
	}
	return out, probs
}

// Normalize returns opts with each name normalized, so the rest of the runner (context,
// step-down, the UI) reads one name however it was written. Names that are malformed or that
// several keys normalize to stay as they are: Check reports them. Nil stays nil.
func (r Rules) Normalize(opts map[string]any) map[string]any {
	if opts == nil {
		return nil
	}
	count := map[string]int{}
	for raw := range opts {
		_, name := r.key(raw)
		count[name]++
	}
	out := make(map[string]any, len(opts))
	for raw, v := range opts {
		k, name := r.key(raw)
		if !ValidName(name) || count[name] > 1 {
			k = raw
		}
		out[k] = v
	}
	return out
}

// Merge is the profile's options under their normalized names with overrides on top (a nil
// override removes the option).
func (r Rules) Merge(opts, overrides map[string]any) map[string]any {
	out := map[string]any{}
	for k, v := range r.Normalize(opts) {
		out[k] = v
	}
	for k, v := range overrides {
		if v == nil {
			delete(out, k)
		} else {
			out[k] = v
		}
	}
	return out
}

// FormatValue renders a number or string as one line of text; errors for what cannot be
// written (§3.6). Booleans are the caller's.
func FormatValue(v any) (string, error) {
	switch x := v.(type) {
	case int:
		return strconv.Itoa(x), nil
	case int64:
		return strconv.FormatInt(x, 10), nil
	case float64:
		if math.IsNaN(x) || math.IsInf(x, 0) {
			return "", fmt.Errorf("must be a finite number")
		}
		return strconv.FormatFloat(x, 'f', -1, 64), nil
	case json.Number:
		f, err := x.Float64()
		if err != nil || math.IsNaN(f) || math.IsInf(f, 0) {
			return "", fmt.Errorf("must be a finite number")
		}
		return string(x), nil
	case string:
		if strings.TrimSpace(x) == "" {
			return "", fmt.Errorf("must not be empty")
		}
		if strings.ContainsAny(x, "\r\n\x00") {
			return "", fmt.Errorf("must be a single line")
		}
		return x, nil
	default:
		return "", fmt.Errorf("must be a string, number or boolean")
	}
}

// CheckValue is Rules.Value for an engine that takes any one-line value or boolean.
func CheckValue(v any) error {
	if _, isBool := v.(bool); isBool {
		return nil
	}
	_, err := FormatValue(v)
	return err
}
