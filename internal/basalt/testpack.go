package basalt

import (
	"encoding/binary"
	"encoding/json"
	"os"
	"path/filepath"
)

// WriteTestPack writes a small synthetic .basalt for tests: header, a tokenizer section and
// the meta section (name, architecture id) at the end, 4 KiB aligned (real packs align to 2 MiB;
// the reader does not care).
func WriteTestPack(path, name, arch string) error {
	return WriteTestPackKV(path, name, map[string]any{"general.architecture": arch, "general.type": "model"})
}

// WriteTestPackKV is WriteTestPack with the meta's gguf_kv given whole.
func WriteTestPackKV(path, name string, kv map[string]any) error {
	meta, _ := json.Marshal(map[string]any{"format": "basalt", "version": 2, "name": name, "gguf_kv": kv})
	secs := []struct {
		name string
		data []byte
	}{{"tokenizer/vocab.json", []byte(`{"a":0}`)}, {"meta", meta}}
	out := make([]byte, HeaderBytes)
	copy(out, Magic)
	binary.LittleEndian.PutUint32(out[8:], Version)
	binary.LittleEndian.PutUint32(out[12:], uint32(len(secs)))
	for i, s := range secs {
		for len(out)%4096 != 0 {
			out = append(out, 0)
		}
		e := out[64+i*128:]
		copy(e, s.name)
		binary.LittleEndian.PutUint64(e[64:], uint64(len(out)))
		binary.LittleEndian.PutUint64(e[72:], uint64(len(s.data)))
		out = append(out, s.data...)
	}
	binary.LittleEndian.PutUint64(out[16:], uint64(len(out)))
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	return os.WriteFile(path, out, 0o644)
}
