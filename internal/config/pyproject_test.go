package config

import (
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

var basaltDeps = []string{"numpy==2.5.3", "jinja2==3.1.6", "markupsafe==3.0.3", "regex==2026.9.10", "pyyaml==6.0.3",
	"tqdm==4.70.1", "pillow==12.3.0", "pypdf==7.0.1", "psutil==7.2.2"}

// Stage 37.2: the 0.8.0 and 0.9.0 files of Basalt.
func TestReadPyprojectBasalt(t *testing.T) {
	for _, f := range []string{"pyproject-0.8.0.toml", "pyproject-0.9.0.toml"} {
		pp, err := ReadPyproject(filepath.Join("testdata", f))
		if err != nil {
			t.Fatalf("%s: %v", f, err)
		}
		if !slices.Equal(pp.Dependencies, basaltDeps) || pp.RequiresPython != ">=3.12" {
			t.Errorf("%s: %+v", f, pp)
		}
	}
}

func TestParsePyproject(t *testing.T) {
	for _, c := range []struct {
		name, in string
		deps     []string
		req      string
	}{
		{"comments, # in strings, literal, trailing comma, CRLF",
			"\xef\xbb\xbf# top\r\n[project]\r\nname = 'x' # c\r\nrequires-python = \">=3.12, <4\"\r\ndependencies = [ # open\r\n" +
				"  \"a==1 ; sys_platform == 'win32'\",  # one\r\n  # alone\r\n  'b#c==2',\r\n  \"\\u00e9==3\",\r\n]\r\n",
			[]string{"a==1 ; sys_platform == 'win32'", "b#c==2", "é==3"}, ">=3.12, <4"},
		{"one line array, no trailing comma", "[project]\ndependencies = [\"a\", \"b\"]\n", []string{"a", "b"}, ""},
		{"empty array", "[project]\ndependencies = []\n", []string{}, ""},
		{"no project", "[tool.uv]\npackage = false\n", nil, ""},
		{"no dependencies key", "[project]\nname = \"x\"\n", nil, ""},
		{"dependencies under another table", "[project]\nname = \"x\"\n[dependency-groups]\ndependencies = [\"t\"]\n" +
			"[tool.x]\nrequires-python = \"2\"\n", nil, ""},
		{"dotted key at root", "project.dependencies = [\"a\"]\n\"project\".requires-python = '>=3.11'\n", []string{"a"}, ">=3.11"},
		{"quoted table name", "[\"project\"]\ndependencies = [\"a\"]\n", []string{"a"}, ""},
		{"other value kinds skipped", "[project]\nversion = 1.5\nx = true\nd = 1979-05-27\nt = { a = 1, b = [1, 2] }\n" +
			"n = [[1, 2], [\"a\"]]\nm = \"\"\"\nmulti \"quoted\"\nline\\\n   joined\"\"\"\nl = '''raw\\n'''\n" +
			"[[array.table]]\nk = 1\n[project.urls]\nhome = \"h\"\n[project]\ndependencies = [\"z\"]\n", []string{"z"}, ""},
	} {
		pp, err := ParsePyproject([]byte(c.in))
		if err != nil {
			t.Errorf("%s: %v", c.name, err)
			continue
		}
		if !slices.Equal(pp.Dependencies, c.deps) || (pp.Dependencies == nil) != (c.deps == nil) || pp.RequiresPython != c.req {
			t.Errorf("%s: %#v %q", c.name, pp.Dependencies, pp.RequiresPython)
		}
	}
}

// Stage 37.3.
func TestPythonRange(t *testing.T) {
	for _, c := range []struct {
		in       string
		min, max int
	}{{">=3.12", 12, 0}, {">= 3.12.1", 12, 0}, {">=3.12,<4", 12, 0}, {"<4, >=3.11", 11, 0}, {"", 10, 0},
		{"garbage", 10, 0}, {">=2.7", 10, 0}, {">3.12", 12, 0}, {"==3.13.*", 13, 14}, {"==3.13.2", 13, 14},
		{">=3.12,<3.14", 12, 14}, {">=3.12,<3.14.1", 12, 15}, {">=3.12,<3.14.0", 12, 14}, {">=3.12,<=3.13", 12, 14},
		{"~=3.12", 12, 0}, {"~=3.12.1", 12, 13}, {"<3.13", 10, 13}, {">=3.11, >=3.12, <3.15, <3.14", 12, 14},
		{">=3.12,!=3.13.0", 12, 0}, {">=3", 10, 0},
		{">=3.9", 10, 0}, {">3.8,<3.12", 10, 12}, {">=3.13,<3.13", 13, 13}, {"<3.10", 10, 10}} {
		if min, max := PythonRange(c.in); min != c.min || max != c.max {
			t.Errorf("%q: [%d, %d), want [%d, %d)", c.in, min, max, c.min, c.max)
		}
	}
}

func TestPythonRangeError(t *testing.T) {
	for _, in := range []string{">=3.13,<3.13", "<3.10", "==3.9.*", ">=3.14,<3.12"} {
		if err := PythonRangeError(in); err == nil || !strings.Contains(err.Error(), "allows no Python 3.10 or newer") {
			t.Errorf("%q: %v", in, err)
		}
	}
	for _, in := range []string{"", ">=3.12", ">=3.12,<3.13", "<3.11", "garbage"} {
		if err := PythonRangeError(in); err != nil {
			t.Errorf("%q: %v", in, err)
		}
	}
}

func TestParsePyprojectErrors(t *testing.T) {
	for _, c := range []struct{ in, want string }{
		{"[project]\ndependencies = 5\n", "project.dependencies must be an array of strings"},
		{"[project]\ndependencies = [\"a\", 1]\n", "project.dependencies must be an array of strings"},
		{"[project]\ndependencies = { a = 1 }\n", "project.dependencies must be an array of strings"},
		{"[project]\nrequires-python = 3.12\n", "line 2: project.requires-python must be a string"},
		{"[project]\nrequires-python = [\">=3\"]\n", "project.requires-python must be a string"},
		{"[project]\ndependencies = [\n \"a\",\n", "unterminated array"},
		{"[project]\ndependencies = [\"a]\n", "line 2: unterminated string"},
		{"[project\n", "unterminated table header"},
		{"[project]\nname \"x\"\n", "expected = after the key"},
		{"[project]\nname = \"x\" y\n", "unexpected 'y' after a value"},
		{"[project]\nname = \"\\q\"\n", "bad escape"},
		{"[project]\ndependencies = [\"a\" \"b\"]\n", "expected , or ]"},
		{"x = \"\"\"never closed\n", "unterminated string"},
		{"\xff = 1\n", "not UTF-8"},
		{"project = { dependencies = [\"numpy\"] }\n", "line 1: project must be a [project] table"},
		{"name = \"x\"\nproject = 5\n", "line 2: project must be a [project] table"},
		{"[project]\ndependencies = [\"a\\n--index-url https://x\"]\n", "line 2: project.dependencies entry"},
		{"[project]\ndependencies = [\n \"a\",\n \" --extra-index-url https://x\",\n]\n", "is not a requirement"},
		{"[project]\ndependencies = [\"-r other.txt\"]\n", "is not a requirement"},
		{"[project]\ndependencies = [\"foo==1 --config-settings=x=y\"]\n", "is not a requirement"},
		{"[project]\ndependencies = [\"foo==1\\t--hash=sha256:00\"]\n", "is not a requirement"},
		{"[project]\ndependencies = [\"pkg @ file:///${USERPROFILE}/x.whl\"]\n", "is not a requirement"},
		{"[project]\ndependencies = [\"foo \\\\\", \"bar\"]\n", "is not a requirement"},
	} {
		_, err := ParsePyproject([]byte(c.in))
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%q: %v, want %q", c.in, err, c.want)
		}
	}
}

// Stage 37 review: the full requires-python check of a base's version.
func TestPythonAllows(t *testing.T) {
	for _, c := range []struct {
		spec, v string
		ok      bool
	}{{"", "3.12.1", true}, {">=3.12", "3.12.0", true}, {">=3.12.4", "3.12.1", false}, {">=3.12.4", "3.13.0", true},
		{">=3.12,!=3.13.*", "3.13.5", false}, {">=3.12,!=3.13.*", "3.14.0", true}, {"!=3.12.1", "3.12.1", false},
		{"!=3.12.1", "3.12.2", true}, {">3.12", "3.12.1", true}, {">3.12", "3.12", false}, {"<3.14", "3.14.0rc1", false},
		{"<3.14", "3.13.9", true}, {"<=3.13", "3.13.0", true}, {"<=3.13", "3.13.1", false}, {"==3.13.*", "3.13.2", true},
		{"==3.13.*", "3.14.0", false}, {"==3.13", "3.13.0", true}, {"~=3.12", "3.14.1", true}, {"~=3.12.1", "3.13.0", false},
		{"~=3.12.1", "3.12.5", true}, {"~=3.12.1", "3.12.0", false}, {">=3.12, <4", "3.13.1", true}, {"garbage", "3.13.1", true},
		{">=3.12", "nonsense", false}} {
		if got := PythonAllows(c.spec, c.v); got != c.ok {
			t.Errorf("%q %q: %v", c.spec, c.v, got)
		}
	}
}

// PEP 508 forms (extras, markers, direct URLs) stay valid pip requirement lines.
func TestPipSafeRequirementAcceptsPEP508(t *testing.T) {
	for _, d := range []string{
		"numpy==2.5.3",
		"uvicorn[standard]>=0.30,<1",
		`pywin32>=306; sys_platform == "win32" and python_version >= "3.12"`,
		"pkg @ https://example.com/pkg-1.0-py3-none-any.whl#sha256=00",
		"my-package ~= 1.2",
	} {
		if !pipSafeRequirement(d) {
			t.Errorf("%q rejected", d)
		}
	}
}
