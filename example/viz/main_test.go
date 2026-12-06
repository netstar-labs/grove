package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestRun runs the example into a temporary directory and checks each page
// holds all four charts and no script.
func TestRun(t *testing.T) {
	dir := t.TempDir()
	if err := run(dir); err != nil {
		t.Fatal(err)
	}
	for _, file := range []string{"binary.html", "regression.html"} {
		b, err := os.ReadFile(filepath.Join(dir, file))
		if err != nil {
			t.Fatal(err)
		}
		s := string(b)
		for _, h := range []string{"What moved this score", "Sweep: ", "Where the model cuts", "the path this row took", "Table view"} {
			if !strings.Contains(s, h) {
				t.Errorf("%s lacks %q", file, h)
			}
		}
		if strings.Contains(strings.ToLower(s), "<script") {
			t.Errorf("%s has a script", file)
		}
		// A binary sweep draws the decision cut; a regression sweep has none.
		if cut := strings.Contains(s, `class="cut"`); cut != (file == "binary.html") {
			t.Errorf("%s: cut line present = %v", file, cut)
		}
	}
}
