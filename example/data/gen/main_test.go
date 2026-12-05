package main

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"
)

// The committed datasets are exactly what gen writes: after changing a rule,
// rerun it (GOWORK=off go run ./example/data/gen) and commit the files.
func TestCommittedFilesMatch(t *testing.T) {
	dir := t.TempDir()
	if err := generate(dir); err != nil {
		t.Fatal(err)
	}
	n := 0
	err := filepath.WalkDir(dir, func(path string, d os.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		rel, _ := filepath.Rel(dir, path)
		want, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		got, err := os.ReadFile(filepath.Join("..", rel))
		if err != nil {
			t.Errorf("%s: not committed (%v); run go run ./example/data/gen", rel, err)
			return nil
		}
		if !bytes.Equal(got, want) {
			t.Errorf("%s differs from what gen writes; run go run ./example/data/gen", rel)
		}
		n++
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if n != 12 {
		t.Errorf("checked %d files, want 12", n)
	}
}

// phishRule is the rule the README states, checked at its corners.
func TestPhishRule(t *testing.T) {
	for _, c := range []struct {
		age, ips, subs, length int
		want                   bool
	}{
		{59, 6, 0, 20, true},   // A at its corner
		{60, 6, 0, 20, false},  // A: age not below 60
		{59, 5, 0, 20, false},  // A: too few addresses
		{5000, 1, 3, 90, true}, // B at its corner
		{5000, 1, 2, 150, false},
		{5000, 1, 5, 89, false},
	} {
		if got := phishRule(c.age, c.ips, c.subs, c.length); got != c.want {
			t.Errorf("phishRule%+v = %v", c, got)
		}
	}
}
