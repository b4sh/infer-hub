package testsrv

import (
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
)

// FakeLlamaVersion is the version line's text after "version: " when the binary is named
// llama-server.exe (the real one: "1.2.0-dev (build 13516, commit 8f3abefc7)", on stderr).
const FakeLlamaVersion = "0.0.0-fake (build 1, commit 0000000)"

// isLlama: the test binary was copied to llama-server.exe (§3.8).
func isLlama() bool {
	exe, _ := os.Executable()
	return strings.EqualFold(filepath.Base(exe), "llama-server.exe")
}

// mainLlama is the llama-server mode.
func mainLlama(argv []string, out io.Writer) int {
	for _, a := range argv {
		if a == "--version" {
			fmt.Fprintln(os.Stderr, "version: "+FakeLlamaVersion)
			fmt.Fprintln(os.Stderr, "built with fake for Windows x86_64")
			return 0
		}
	}
	fmt.Fprintln(out, "error: the fake llama-server is not built yet")
	return 1
}
