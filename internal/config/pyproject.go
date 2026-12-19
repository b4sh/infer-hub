package config

import (
	"bytes"
	"fmt"
	"os"
	"regexp"
	"strconv"
	"strings"
	"unicode/utf8"
)

// Pyproject is what the runner reads from a Basalt install's pyproject.toml (§3.5, Basalt 0.8.0+).
type Pyproject struct {
	Dependencies   []string // [project].dependencies, PEP 508 strings in file order
	RequiresPython string   // [project].requires-python ("" when absent)
}

// DefaultMinPythonMinor is the lowest Python 3 minor version when requires-python says nothing usable.
const DefaultMinPythonMinor = 10

var pyClauseRE = regexp.MustCompile(`^(>=|<=|~=|==|>|<)\s*(\d+)(?:\.(\d+))?(?:\.(\d+))?(\.\*)?$`)

// PythonRange is the Python 3 minor versions a requires-python value allows (§3.5): min, and
// max exclusive (0 = no upper limit). Clauses >=, >, <, <=, ~= and == (also X.Y.*) on 3.x narrow
// the range; <4 and other clauses are ignored. The minimum is never below 3.10 (also with no
// usable lower clause). The range may be empty (maxMinor <= minMinor): see PythonRangeError.
func PythonRange(requiresPython string) (minMinor, maxMinor int) {
	lo, hi := -1, 0
	setLo := func(n int) { lo = max(lo, n) }
	setHi := func(n int) {
		if hi == 0 || n < hi {
			hi = n
		}
	}
	for _, c := range strings.Split(requiresPython, ",") {
		m := pyClauseRE.FindStringSubmatch(strings.TrimSpace(c))
		if m == nil || m[2] != "3" || m[3] == "" {
			continue
		}
		y, _ := strconv.Atoi(m[3])
		patch := m[4] != "" && m[4] != "0"
		switch m[1] {
		case ">=", ">":
			setLo(y)
		case "<":
			if patch {
				setHi(y + 1)
			} else {
				setHi(y)
			}
		case "<=":
			setHi(y + 1)
		case "~=":
			setLo(y)
			if m[4] != "" {
				setHi(y + 1)
			}
		case "==":
			setLo(y)
			setHi(y + 1)
		}
	}
	return max(lo, DefaultMinPythonMinor), hi
}

// PythonRangeError is the error for a requires-python value that allows no Python 3 version the
// runner uses (PythonRange gives an empty range), nil otherwise.
func PythonRangeError(requiresPython string) error {
	if lo, hi := PythonRange(requiresPython); hi > 0 && hi <= lo {
		return fmt.Errorf("requires-python %q allows no Python 3.%d or newer", requiresPython, DefaultMinPythonMinor)
	}
	return nil
}

var pySpecRE = regexp.MustCompile(`^(===|~=|==|!=|>=|<=|>|<)\s*(\d+(?:\.\d+)*)(\.\*)?$`)

// PythonAllows tells whether a Python version ("3.12.1", also "3.14.0rc1": only its release
// numbers count) satisfies requiresPython (§3.5): every clause >=, >, <, <=, ==, !=, ~= and ===
// (also == / != X.Y.*) is checked on the release numbers; clauses it cannot read are ignored.
func PythonAllows(requiresPython, version string) bool {
	v := releaseOf(version)
	if v == nil {
		return false
	}
	for _, c := range strings.Split(requiresPython, ",") {
		m := pySpecRE.FindStringSubmatch(strings.TrimSpace(c))
		if m == nil {
			continue
		}
		spec := releaseOf(m[2])
		wild := m[3] != ""
		cmp := cmpRelease(v, spec)
		ok := true
		switch m[1] {
		case ">=":
			ok = cmp >= 0
		case ">":
			ok = cmp > 0
		case "<=":
			ok = cmp <= 0
		case "<":
			ok = cmp < 0
		case "==", "===":
			ok = (wild && hasPrefix(v, spec)) || (!wild && cmp == 0)
		case "!=":
			ok = !((wild && hasPrefix(v, spec)) || (!wild && cmp == 0))
		case "~=":
			ok = len(spec) >= 2 && cmp >= 0 && hasPrefix(v, spec[:len(spec)-1])
		}
		if !ok {
			return false
		}
	}
	return true
}

// releaseOf is the leading release numbers of a version ("3.14.0rc1" → [3 14 0]), nil when none.
func releaseOf(s string) []int {
	var out []int
	for _, p := range strings.Split(s, ".") {
		end := 0
		for end < len(p) && p[end] >= '0' && p[end] <= '9' {
			end++
		}
		if end == 0 {
			break
		}
		n, err := strconv.Atoi(p[:end])
		if err != nil {
			return nil
		}
		out = append(out, n)
		if end < len(p) {
			break
		}
	}
	return out
}

// cmpRelease compares release numbers, missing ones being 0.
func cmpRelease(a, b []int) int {
	for i := 0; i < max(len(a), len(b)); i++ {
		x, y := 0, 0
		if i < len(a) {
			x = a[i]
		}
		if i < len(b) {
			y = b[i]
		}
		if x != y {
			if x < y {
				return -1
			}
			return 1
		}
	}
	return 0
}

// hasPrefix tells whether v starts with the release numbers p (missing ones in v being 0).
func hasPrefix(v, p []int) bool {
	for i, n := range p {
		x := 0
		if i < len(v) {
			x = v[i]
		}
		if x != n {
			return false
		}
	}
	return true
}

// ReadPyproject reads path with a TOML-subset reader (§3.5): tables, array tables, dotted and
// quoted keys, basic / literal / multi-line strings, arrays (also multi-line, with comments and a
// trailing comma), inline tables and bare scalars; only project.dependencies (array of strings)
// and project.requires-python (string) are kept.
func ReadPyproject(path string) (Pyproject, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return Pyproject{}, err
	}
	pp, err := ParsePyproject(b)
	if err != nil {
		return Pyproject{}, fmt.Errorf("%s: %w", path, err)
	}
	return pp, nil
}

// ParsePyproject is ReadPyproject on bytes.
func ParsePyproject(b []byte) (Pyproject, error) {
	b = bytes.TrimPrefix(b, []byte("\xef\xbb\xbf"))
	b = bytes.ReplaceAll(b, []byte("\r\n"), []byte("\n"))
	if !utf8.Valid(b) {
		return Pyproject{}, fmt.Errorf("not UTF-8")
	}
	p := &tomlParser{s: []rune(string(b)), line: 1}
	var out Pyproject
	table := ""
	for {
		p.skipBlank()
		if p.eof() {
			return out, nil
		}
		if p.peek() == '[' {
			name, err := p.header()
			if err != nil {
				return Pyproject{}, err
			}
			table = name
			continue
		}
		line := p.line
		key, err := p.key()
		if err != nil {
			return Pyproject{}, err
		}
		p.skipSpace()
		if p.eof() || p.peek() != '=' {
			return Pyproject{}, p.errf("expected = after the key %q", key)
		}
		p.pos++
		v, err := p.value()
		if err != nil {
			return Pyproject{}, err
		}
		if err := p.endOfLine(); err != nil {
			return Pyproject{}, err
		}
		full := key
		if table != "" {
			full = table + "." + key
		}
		switch full {
		case "project":
			// project = { … } would hide dependencies from this reader: say so instead of skipping it
			return Pyproject{}, fmt.Errorf("line %d: project must be a [project] table, not a value", line)
		case "project.dependencies":
			deps, ok := v.strings()
			if !ok {
				return Pyproject{}, fmt.Errorf("line %d: project.dependencies must be an array of strings", line)
			}
			for _, d := range deps {
				// each entry becomes one line of a pip requirements file: no pip options, no extra lines
				if !pipSafeRequirement(d) {
					return Pyproject{}, fmt.Errorf("line %d: project.dependencies entry %q is not a requirement", line, d)
				}
			}
			out.Dependencies = deps
		case "project.requires-python":
			if v.kind != tomlString {
				return Pyproject{}, fmt.Errorf("line %d: project.requires-python must be a string", line)
			}
			out.RequiresPython = v.s
		}
	}
}

// pipOptionRE is a pip option after a requirement on a requirements-file line ("x --hash=…").
var pipOptionRE = regexp.MustCompile(`\s-`)

// pipSafeRequirement tells whether d, written as one line of a pip requirements file, means to
// pip what it means as a PEP 508 string: none of the pip syntax PEP 508 never uses — no line
// break, no leading option, no option after the requirement, no ${VAR} expansion, no trailing
// backslash joining the next line.
func pipSafeRequirement(d string) bool {
	t := strings.TrimSpace(d)
	return !strings.ContainsAny(d, "\r\n") && !strings.HasPrefix(t, "-") && !pipOptionRE.MatchString(t) &&
		!strings.Contains(d, "${") && !strings.HasSuffix(t, `\`)
}

type tomlKind int

const (
	tomlString tomlKind = iota
	tomlArray
	tomlTable // inline table (contents skipped)
	tomlOther // number, bool, date
)

type tomlValue struct {
	kind tomlKind
	s    string
	arr  []tomlValue
}

func (v tomlValue) strings() ([]string, bool) {
	if v.kind != tomlArray {
		return nil, false
	}
	out := []string{}
	for _, e := range v.arr {
		if e.kind != tomlString {
			return nil, false
		}
		out = append(out, e.s)
	}
	return out, true
}

type tomlParser struct {
	s    []rune
	pos  int
	line int
}

func (p *tomlParser) eof() bool  { return p.pos >= len(p.s) }
func (p *tomlParser) peek() rune { return p.s[p.pos] }

func (p *tomlParser) has(prefix string) bool {
	r := []rune(prefix)
	if p.pos+len(r) > len(p.s) {
		return false
	}
	for i, c := range r {
		if p.s[p.pos+i] != c {
			return false
		}
	}
	return true
}

func (p *tomlParser) errf(format string, a ...any) error {
	return fmt.Errorf("line %d: %s", p.line, fmt.Sprintf(format, a...))
}

// skipSpace skips spaces and tabs.
func (p *tomlParser) skipSpace() {
	for !p.eof() && (p.peek() == ' ' || p.peek() == '\t') {
		p.pos++
	}
}

// skipComment skips a comment up to (not including) the newline.
func (p *tomlParser) skipComment() {
	if !p.eof() && p.peek() == '#' {
		for !p.eof() && p.peek() != '\n' {
			p.pos++
		}
	}
}

// skipBlank skips spaces, comments and newlines.
func (p *tomlParser) skipBlank() {
	for {
		p.skipSpace()
		p.skipComment()
		if p.eof() || p.peek() != '\n' {
			return
		}
		p.pos++
		p.line++
	}
}

// endOfLine accepts spaces and a comment up to a newline or the end.
func (p *tomlParser) endOfLine() error {
	p.skipSpace()
	p.skipComment()
	if p.eof() {
		return nil
	}
	if p.peek() != '\n' {
		return p.errf("unexpected %q after a value", p.peek())
	}
	p.pos++
	p.line++
	return nil
}

// header reads [table] or [[array.table]] and returns the dotted name.
func (p *tomlParser) header() (string, error) {
	p.pos++
	double := !p.eof() && p.peek() == '['
	if double {
		p.pos++
	}
	p.skipSpace()
	name, err := p.key()
	if err != nil {
		return "", err
	}
	p.skipSpace()
	closing := "]"
	if double {
		closing = "]]"
	}
	if !p.has(closing) {
		return "", p.errf("unterminated table header")
	}
	p.pos += len(closing)
	return name, p.endOfLine()
}

// key reads a bare, quoted or dotted key; parts are joined with ".".
func (p *tomlParser) key() (string, error) {
	var parts []string
	for {
		p.skipSpace()
		if p.eof() {
			return "", p.errf("expected a key")
		}
		switch c := p.peek(); {
		case c == '"' || c == '\'':
			v, err := p.value()
			if err != nil {
				return "", err
			}
			parts = append(parts, v.s)
		case isBareKey(c):
			start := p.pos
			for !p.eof() && isBareKey(p.peek()) {
				p.pos++
			}
			parts = append(parts, string(p.s[start:p.pos]))
		default:
			return "", p.errf("unexpected %q in a key", c)
		}
		p.skipSpace()
		if p.eof() || p.peek() != '.' {
			return strings.Join(parts, "."), nil
		}
		p.pos++
	}
}

func isBareKey(c rune) bool {
	return c >= 'A' && c <= 'Z' || c >= 'a' && c <= 'z' || c >= '0' && c <= '9' || c == '_' || c == '-'
}

// value reads one value starting after optional spaces.
func (p *tomlParser) value() (tomlValue, error) {
	p.skipSpace()
	if p.eof() {
		return tomlValue{}, p.errf("expected a value")
	}
	switch c := p.peek(); {
	case p.has(`"""`):
		return p.multiString(`"""`, true)
	case p.has(`'''`):
		return p.multiString(`'''`, false)
	case c == '"':
		return p.basicString()
	case c == '\'':
		return p.literalString()
	case c == '[':
		return p.array()
	case c == '{':
		return p.inlineTable()
	default:
		start := p.pos
		for !p.eof() && !strings.ContainsRune(",]}#\n", p.peek()) {
			p.pos++
		}
		s := strings.TrimSpace(string(p.s[start:p.pos]))
		if s == "" {
			return tomlValue{}, p.errf("expected a value")
		}
		return tomlValue{kind: tomlOther, s: s}, nil
	}
}

func (p *tomlParser) basicString() (tomlValue, error) {
	p.pos++
	var sb strings.Builder
	for {
		if p.eof() || p.peek() == '\n' {
			return tomlValue{}, p.errf("unterminated string")
		}
		c := p.peek()
		p.pos++
		switch c {
		case '"':
			return tomlValue{kind: tomlString, s: sb.String()}, nil
		case '\\':
			if err := p.escape(&sb); err != nil {
				return tomlValue{}, err
			}
		default:
			sb.WriteRune(c)
		}
	}
}

func (p *tomlParser) literalString() (tomlValue, error) {
	p.pos++
	start := p.pos
	for {
		if p.eof() || p.peek() == '\n' {
			return tomlValue{}, p.errf("unterminated string")
		}
		if p.peek() == '\'' {
			s := string(p.s[start:p.pos])
			p.pos++
			return tomlValue{kind: tomlString, s: s}, nil
		}
		p.pos++
	}
}

// multiString reads a multi-line basic (escapes) or literal (raw) string; a newline right
// after the opening delimiter is dropped.
func (p *tomlParser) multiString(delim string, escapes bool) (tomlValue, error) {
	p.pos += 3
	if !p.eof() && p.peek() == '\n' {
		p.pos++
		p.line++
	}
	var sb strings.Builder
	for {
		if p.eof() {
			return tomlValue{}, p.errf("unterminated string")
		}
		if p.has(delim) {
			p.pos += 3
			// up to two quotes right before the closing delimiter belong to the string
			for i := 0; i < 2 && !p.eof() && string(p.peek()) == delim[:1]; i++ {
				sb.WriteRune(p.peek())
				p.pos++
			}
			return tomlValue{kind: tomlString, s: sb.String()}, nil
		}
		c := p.peek()
		p.pos++
		if c == '\n' {
			p.line++
		}
		if escapes && c == '\\' {
			if j := p.pos; func() bool { // line-ending backslash: trims the newline and the next blanks
				for j < len(p.s) && (p.s[j] == ' ' || p.s[j] == '\t') {
					j++
				}
				return j < len(p.s) && p.s[j] == '\n'
			}() {
				for !p.eof() && strings.ContainsRune(" \t\n", p.peek()) {
					if p.peek() == '\n' {
						p.line++
					}
					p.pos++
				}
				continue
			}
			if err := p.escape(&sb); err != nil {
				return tomlValue{}, err
			}
			continue
		}
		sb.WriteRune(c)
	}
}

// escape reads the escape after a backslash.
func (p *tomlParser) escape(sb *strings.Builder) error {
	if p.eof() {
		return p.errf("unterminated string")
	}
	c := p.peek()
	p.pos++
	switch c {
	case 'b':
		sb.WriteByte('\b')
	case 't':
		sb.WriteByte('\t')
	case 'n':
		sb.WriteByte('\n')
	case 'f':
		sb.WriteByte('\f')
	case 'r':
		sb.WriteByte('\r')
	case 'e':
		sb.WriteByte(0x1b)
	case '"', '\\':
		sb.WriteRune(c)
	case 'u', 'U':
		n := 4
		if c == 'U' {
			n = 8
		}
		if p.pos+n > len(p.s) {
			return p.errf("short \\%c escape", c)
		}
		v, err := strconv.ParseUint(string(p.s[p.pos:p.pos+n]), 16, 32)
		if err != nil || !utf8.ValidRune(rune(v)) {
			return p.errf("bad \\%c escape", c)
		}
		sb.WriteRune(rune(v))
		p.pos += n
	default:
		return p.errf("bad escape \\%c", c)
	}
	return nil
}

func (p *tomlParser) array() (tomlValue, error) {
	p.pos++
	out := tomlValue{kind: tomlArray}
	for {
		p.skipBlank()
		if p.eof() {
			return tomlValue{}, p.errf("unterminated array")
		}
		if p.peek() == ']' {
			p.pos++
			return out, nil
		}
		v, err := p.value()
		if err != nil {
			return tomlValue{}, err
		}
		out.arr = append(out.arr, v)
		p.skipBlank()
		if p.eof() {
			return tomlValue{}, p.errf("unterminated array")
		}
		switch p.peek() {
		case ',':
			p.pos++
		case ']':
		default:
			return tomlValue{}, p.errf("expected , or ] in an array, got %q", p.peek())
		}
	}
}

func (p *tomlParser) inlineTable() (tomlValue, error) {
	p.pos++
	for {
		p.skipBlank()
		if p.eof() {
			return tomlValue{}, p.errf("unterminated inline table")
		}
		if p.peek() == '}' {
			p.pos++
			return tomlValue{kind: tomlTable}, nil
		}
		if _, err := p.key(); err != nil {
			return tomlValue{}, err
		}
		p.skipSpace()
		if p.eof() || p.peek() != '=' {
			return tomlValue{}, p.errf("expected = in an inline table")
		}
		p.pos++
		if _, err := p.value(); err != nil {
			return tomlValue{}, err
		}
		p.skipBlank()
		if !p.eof() && p.peek() == ',' {
			p.pos++
		}
	}
}
