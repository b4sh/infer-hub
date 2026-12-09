package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"time"

	"infer-hub/internal/winproc"
)

// instanceFile records the running instance's UI URL in the config dir (SPEC §2.1).
const instanceFile = "instance.json"

type instanceInfo struct {
	PID int    `json:"pid"`
	URL string `json:"url"`
}

// instanceWait is how long a second start waits for the first one to write instanceFile. The
// first one writes it once its UI listens, after Init, which runs `--version` probes with 15 s
// timeouts each; the wait ends as soon as the file is there.
var instanceWait = 60 * time.Second

func writeInstance(dir, url string) error {
	b, _ := json.Marshal(instanceInfo{PID: os.Getpid(), URL: url})
	p := filepath.Join(dir, instanceFile)
	tmp := p + ".tmp"
	if err := os.WriteFile(tmp, b, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, p)
}

func removeInstance(dir string) { os.Remove(filepath.Join(dir, instanceFile)) }

func readInstance(dir string) (instanceInfo, error) {
	var in instanceInfo
	b, err := os.ReadFile(filepath.Join(dir, instanceFile))
	if err != nil {
		return in, err
	}
	if err := json.Unmarshal(b, &in); err != nil {
		return in, err
	}
	if in.URL == "" {
		return in, fmt.Errorf("%s has no url", instanceFile)
	}
	return in, nil
}

// readLiveInstance is readInstance for a second start: a file whose process is gone is left
// over from a crash, not written by the instance that holds the lock (it removes such a file
// when it takes the lock, but a second start may read it just before).
func readLiveInstance(dir string) (instanceInfo, error) {
	in, err := readInstance(dir)
	if err == nil && !processAlive(in.PID) {
		err = fmt.Errorf("%s is left over from process %d, which is gone", instanceFile, in.PID)
	}
	return in, err
}

// processAlive is winproc.ProcessAlive (a test seam).
var processAlive = winproc.ProcessAlive

// forwardToRunning hands this start over to the instance that holds the lock: it opens that
// instance's UI and asks it to start --start. Messages go to stderr (tray mode shows them only
// on failure).
func forwardToRunning(dir string, o cliOptions, stderr io.Writer, h hooks) int {
	var in instanceInfo
	var err error
	for deadline := time.Now().Add(instanceWait); ; time.Sleep(100 * time.Millisecond) {
		// the running instance writes the file once its UI listens
		if in, err = readLiveInstance(dir); err == nil || time.Now().After(deadline) {
			break
		}
	}
	if err != nil {
		fmt.Fprintf(stderr, "infer-hub: another infer-hub with config %s is running but does not answer (%v)\n", dir, err)
		return 1
	}
	fmt.Fprintf(stderr, "infer-hub is already running (pid %d): %s\n", in.PID, in.URL)
	code := 0
	if o.start != "" {
		body, _ := json.Marshal(map[string]string{"profileId": o.start})
		c := &http.Client{Timeout: 10 * time.Second}
		resp, err := c.Post(in.URL+"api/server/start", "application/json", bytes.NewReader(body))
		if err != nil {
			fmt.Fprintf(stderr, "infer-hub: cannot start %q in the running instance: %v\n", o.start, err)
			code = 1
		} else {
			msg, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
			resp.Body.Close()
			if resp.StatusCode/100 != 2 {
				var e struct {
					Error string `json:"error"`
				}
				json.Unmarshal(msg, &e)
				fmt.Fprintf(stderr, "infer-hub: cannot start %q: %s\n", o.start, e.Error)
				code = 1
			}
		}
	}
	if !o.noBrowser {
		open := h.openBrowser
		if open == nil {
			open = openBrowser
		}
		if err := open(in.URL); err != nil {
			fmt.Fprintf(stderr, "infer-hub: cannot open the browser: %v\n", err)
		}
	}
	return code
}
