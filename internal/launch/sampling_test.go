package launch

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"infer-hub/internal/config"
	"infer-hub/internal/memopts/memtest"
)

// Stage 34.3: ninfer does not read the model's values, so the ini gets those the profile does not
// set; Launch.Options holds only the profile's.
func TestSamplingIni(t *testing.T) {
	dir := t.TempDir()
	os.WriteFile(filepath.Join(dir, "m.ninfer"), memtest.WithGenerationConfig(`{"temperature":1.0,"top_p":0.95,"top_k":20}`, 0), 0o644)
	os.WriteFile(filepath.Join(dir, "none.ninfer"), memtest.WithGenerationConfig(`{}`, 0), 0o644)
	for _, c := range []struct {
		name, model string
		opts        map[string]any
		want        string
	}{
		{"unchanged", "m.ninfer", map[string]any{"max-context": 4096}, "max-context = 4096\ntemperature = 1\ntop-p = 0.95\ntop-k = 20\nstructured-output = true\n"},
		{"changed", "m.ninfer", map[string]any{"temperature": 0, "seed": 7}, "seed = 7\ntemperature = 0\ntop-p = 0.95\ntop-k = 20\nstructured-output = true\n"},
		{"no values", "none.ninfer", map[string]any{}, "none.ninfer\nstructured-output = true\n"},
		{"missing model", "gone.ninfer", map[string]any{"top-k": 5}, "top-k = 5\nstructured-output = true\n"},
	} {
		t.Run(c.name, func(t *testing.T) {
			p := config.DefaultProfile("p", c.model)
			p.Options = c.opts
			l, err := Build(Input{Profile: &p, ModelsDir: dir})
			if err != nil {
				t.Fatal(err)
			}
			if !strings.HasSuffix(l.Ini, c.want) {
				t.Errorf("ini:\n%s\nwant the end\n%s", l.Ini, c.want)
			}
			if len(l.Options) != len(c.opts) {
				t.Errorf("options %v", l.Options)
			}
		})
	}
}
