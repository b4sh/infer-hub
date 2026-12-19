// Package fakepy is a fake Python (and `py` launcher) for tests: the test binary runs as one
// when FAKE_PYTHON=1. Call MaybeRun first in TestMain.
//
//	py.exe -0p              prints FAKE_PY_LIST ("\n" separated; "none": "No installed Pythons
//	                        found!" and exit 1); default one 3.13 line naming FAKE_PY_SELF
//	python.exe --version    prints "Python <v>": v from version.txt next to the exe, else
//	                        FAKE_PY_VERSION (default 3.13.1)
//	python.exe -m venv DIR  makes DIR\Scripts\python.exe (a copy of itself); FAKE_VENV_EXIT
//	python.exe -m pip ...   prints a few lines, sleeps FAKE_PIP_SLEEP_MS, exits FAKE_PIP_EXIT
//	                        (non-zero: an "ERROR: …" line first); appends a line to
//	                        FAKE_PIP_LOG when set
//	uv.exe sync ...         a fake uv: appends a JSON line {args, cwd, env} (env =
//	                        UV_PROJECT_ENVIRONMENT) to FAKE_UV_LOG when set, prints a few lines,
//	                        sleeps FAKE_UV_SLEEP_MS, exits FAKE_UV_EXIT (non-zero: "error: …",
//	                        "  cause: …" and "hint: …" lines), else makes
//	                        UV_PROJECT_ENVIRONMENT\Scripts\python.exe
package fakepy

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

// Env is the environment that makes a started copy of the test binary a fake Python.
func Env(kv ...string) []string {
	return append(append(os.Environ(), "FAKE_PYTHON=1"), kv...)
}

// Install copies the test binary to path (a fake python.exe or py.exe) and returns path.
func Install(path string) (string, error) {
	self, err := os.Executable()
	if err != nil {
		return "", err
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return "", err
	}
	return path, copyFile(self, path)
}

func copyFile(src, dst string) error {
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	out, err := os.Create(dst)
	if err != nil {
		return err
	}
	if _, err := io.Copy(out, in); err != nil {
		out.Close()
		return err
	}
	return out.Close()
}

// MaybeRun runs the fake and exits when FAKE_PYTHON=1.
func MaybeRun() {
	if os.Getenv("FAKE_PYTHON") != "1" {
		return
	}
	os.Exit(run(os.Args[1:]))
}

func envInt(k string, def int) int {
	if n, err := strconv.Atoi(os.Getenv(k)); err == nil {
		return n
	}
	return def
}

func run(args []string) int {
	switch {
	case len(args) == 1 && args[0] == "-0p":
		list := os.Getenv("FAKE_PY_LIST")
		if list == "none" {
			fmt.Println("No installed Pythons found!")
			return 1
		}
		if list == "" {
			list = " -V:3.13 *        " + os.Getenv("FAKE_PY_SELF")
		}
		fmt.Println(strings.ReplaceAll(list, `\n`, "\n"))
		return 0
	case len(args) == 1 && args[0] == "--version":
		v := os.Getenv("FAKE_PY_VERSION")
		if exe, err := os.Executable(); err == nil {
			if b, err := os.ReadFile(filepath.Join(filepath.Dir(exe), "version.txt")); err == nil {
				v = strings.TrimSpace(string(b))
			}
		}
		if v == "" {
			v = "3.13.1"
		}
		fmt.Println("Python " + v)
		return 0
	case len(args) == 3 && args[0] == "-m" && args[1] == "venv":
		if c := envInt("FAKE_VENV_EXIT", 0); c != 0 {
			fmt.Fprintln(os.Stderr, "Error: venv failed")
			return c
		}
		if _, err := Install(filepath.Join(args[2], "Scripts", "python.exe")); err != nil {
			fmt.Fprintln(os.Stderr, err)
			return 1
		}
		return 0
	case len(args) >= 3 && args[0] == "-m" && args[1] == "pip":
		if f := os.Getenv("FAKE_PIP_LOG"); f != "" {
			if fh, err := os.OpenFile(f, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644); err == nil {
				fmt.Fprintln(fh, strings.Join(args, " "))
				fh.Close()
			}
		}
		fmt.Println("Collecting jinja2==3.1.6")
		fmt.Println("  Downloading jinja2-3.1.6-py3-none-any.whl (134 kB)")
		time.Sleep(time.Duration(envInt("FAKE_PIP_SLEEP_MS", 0)) * time.Millisecond)
		if c := envInt("FAKE_PIP_EXIT", 0); c != 0 {
			fmt.Fprintln(os.Stderr, "ERROR: Could not find a version that satisfies the requirement jinja2==3.1.6 (from versions: none)")
			fmt.Fprintln(os.Stderr, "ERROR: No matching distribution found for jinja2==3.1.6")
			return c
		}
		fmt.Println("Successfully installed jinja2-3.1.6 markupsafe-3.0.3")
		return 0
	}
	if len(args) >= 1 && args[0] == "sync" {
		return uvSync(args)
	}
	fmt.Fprintf(os.Stderr, "fakepy: unexpected arguments %q\n", args)
	return 2
}

// UVCall is one line of FAKE_UV_LOG.
type UVCall struct {
	Args []string `json:"args"`
	Cwd  string   `json:"cwd"`
	Env  string   `json:"env"` // UV_PROJECT_ENVIRONMENT
}

func uvSync(args []string) int {
	env := os.Getenv("UV_PROJECT_ENVIRONMENT")
	if f := os.Getenv("FAKE_UV_LOG"); f != "" {
		cwd, _ := os.Getwd()
		b, _ := json.Marshal(UVCall{Args: args, Cwd: cwd, Env: env})
		if fh, err := os.OpenFile(f, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644); err == nil {
			fmt.Fprintln(fh, string(b))
			fh.Close()
		}
	}
	fmt.Fprintln(os.Stderr, "Using CPython 3.13.1 interpreter at: python.exe")
	fmt.Fprintln(os.Stderr, "Creating virtual environment at: "+env)
	fmt.Fprintln(os.Stderr, "Downloading numpy (12.0MiB)")
	time.Sleep(time.Duration(envInt("FAKE_UV_SLEEP_MS", 0)) * time.Millisecond)
	if c := envInt("FAKE_UV_EXIT", 0); c != 0 {
		fmt.Fprintln(os.Stderr, "error: Failed to download `psutil==7.2.2`")
		fmt.Fprintln(os.Stderr, "  cause: tcp connect error")
		fmt.Fprintln(os.Stderr, "")
		fmt.Fprintln(os.Stderr, "hint: `psutil` (v7.2.2) was included because `basalt` (v0) depends on `psutil`")
		return c
	}
	if env == "" {
		fmt.Fprintln(os.Stderr, "fakepy: no UV_PROJECT_ENVIRONMENT")
		return 2
	}
	if _, err := Install(filepath.Join(env, "Scripts", "python.exe")); err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	fmt.Fprintln(os.Stderr, "Installed 10 packages in 254ms")
	return 0
}
