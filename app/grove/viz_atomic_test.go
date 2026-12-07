package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// noTemps fails if dir holds anything but the named files.
func noTemps(t *testing.T, dir string, want ...string) {
	t.Helper()
	ents, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	var got []string
	for _, e := range ents {
		got = append(got, e.Name())
	}
	if strings.Join(got, ",") != strings.Join(want, ",") {
		t.Errorf("%s holds %v, want %v", dir, got, want)
	}
}

func TestVizWriteReplacesAndLeavesNoTemp(t *testing.T) {
	dir, model := whyFixture(t)
	review := filepath.Join(dir, "review.csv")
	outDir := t.TempDir()
	out := filepath.Join(outDir, "page.html")
	if err := os.WriteFile(out, []byte("old"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := vizCmd([]string{"-model", model, "-in", review, "-row", "1", "-o", out, "-sweeps", "0"}); err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(out)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(string(b), "<!DOCTYPE html>") || !strings.HasSuffix(strings.TrimSpace(string(b)), "</html>") {
		t.Errorf("the old file was not replaced by the whole page: %.60q", b)
	}
	if fi, err := os.Stat(out); err != nil || fi.Mode().Perm() != 0o600 {
		t.Errorf("replaced file mode %v (%v), want it kept at 0600", fi.Mode().Perm(), err)
	}
	noTemps(t, outDir, "page.html")
}

func TestVizWriteFailureLeavesNoTemp(t *testing.T) {
	dir, model := whyFixture(t)
	review := filepath.Join(dir, "review.csv")
	outDir := t.TempDir()
	// -o names an existing directory: the rename fails after the page is written.
	target := filepath.Join(outDir, "page.html")
	if err := os.Mkdir(target, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := vizCmd([]string{"-model", model, "-in", review, "-row", "1", "-o", target, "-sweeps", "0"}); err == nil {
		t.Fatal("writing over a directory did not fail")
	}
	noTemps(t, outDir, "page.html")
	// A missing directory fails at the temporary file.
	if err := vizCmd([]string{"-model", model, "-in", review, "-row", "1", "-o", filepath.Join(outDir, "no", "page.html"), "-sweeps", "0"}); err == nil {
		t.Fatal("writing into a missing directory did not fail")
	}
	noTemps(t, outDir, "page.html")
}
