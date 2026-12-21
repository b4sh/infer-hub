package gpu

import (
	"context"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

func f(v float64) *float64 { return &v }

func TestParseRealOutput(t *testing.T) {
	got := ParseCSV("0, NVIDIA GeForce RTX 5070 Ti, 16303, 15323, 673, 621.14, 15.66, 300.00\r\n")
	want := []GPU{{0, "NVIDIA GeForce RTX 5070 Ti", 16303, 15323, 673, "621.14", f(15.66), f(300)}}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("%+v", got)
	}
}

func TestParseNoPower(t *testing.T) {
	got := ParseCSV("0, Laptop GPU, 8188, 8000, 188, 580.1, [N/A], [N/A]\n" +
		"1, B, 100, 50, 50, 1, [Not Supported], 250.00\n" +
		"2, C, 100, 50, 50, 1, 42.5, \n")
	want := []GPU{{0, "Laptop GPU", 8188, 8000, 188, "580.1", nil, nil},
		{1, "B", 100, 50, 50, "1", nil, f(250)},
		{2, "C", 100, 50, 50, "1", f(42.5), nil}}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("%+v", got)
	}
}

func TestParseSeveralAndJunk(t *testing.T) {
	got := ParseCSV("0, A, 100, 50, 50, 1, 10, 20\n1, Weird, Name, 200, 150, 50, 1, 30, 40\n\nNVIDIA-SMI has failed\n2, [N/A], [N/A], 1, 1, 1, 1, 1\n0, Old, 100, 50, 50, 1\n")
	want := []GPU{{0, "A", 100, 50, 50, "1", f(10), f(20)}, {1, "Weird, Name", 200, 150, 50, "1", f(30), f(40)}}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("%+v", got)
	}
	if got := ParseCSV(""); got == nil || len(got) != 0 {
		t.Fatalf("empty: %#v", got)
	}
}

func TestMissingExe(t *testing.T) {
	if _, err := List(context.Background(), filepath.Join(t.TempDir(), "no-such-nvidia-smi.exe")); err == nil {
		t.Fatal("no error for a missing exe")
	}
}

func TestRealNvidiaSmi(t *testing.T) {
	gs, err := List(context.Background(), "")
	if err != nil {
		if os.Getenv("NINFER_REQUIRE_GPU") != "" {
			t.Fatal(err)
		}
		t.Skip("no nvidia-smi:", err)
	}
	if len(gs) == 0 || gs[0].TotalMiB <= 0 || gs[0].FreeMiB > gs[0].TotalMiB || gs[0].Name == "" {
		t.Fatalf("%+v", gs)
	}
	if os.Getenv("NINFER_REQUIRE_GPU") != "" && (gs[0].PowerW == nil || gs[0].PowerLimitW == nil) {
		t.Fatalf("%+v", gs)
	}
}
