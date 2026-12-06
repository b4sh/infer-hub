package testsrv

import (
	"encoding/binary"
	"strings"
)

// ModelFile is the start of a .ninfer file whose manifest names textModelType (Stage 19): the
// 32-byte header, the manifest padded with blanks, and a few bytes of data.
func ModelFile(textModelType string) []byte {
	manifest := `{"components":{"text":{"config":{"architectures":["X"],"model_type":"` + textModelType + `"}}},"objects":[]}`
	body := manifest + strings.Repeat(" ", 64)
	b := append([]byte("NINFER\x00\x03"), make([]byte, 24)...)
	binary.LittleEndian.PutUint64(b[8:16], uint64(len(body)))
	return append(append(b, body...), "data"...)
}
