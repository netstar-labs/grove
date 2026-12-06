package main

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/netstar-labs/grove"
)

// writeCSV writes a CSV file of the given text into dir and returns its path.
func writeCSV(t *testing.T, dir, name, text string) string {
	t.Helper()
	p := filepath.Join(dir, name)
	if err := os.WriteFile(p, []byte(text), 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

// An Excel "CSV UTF-8" file starts with a byte-order mark. It is not part of
// the first column's name, so the default -ignore must still drop "source".
func TestReadCSVStripsBOM(t *testing.T) {
	dir := t.TempDir()
	var sb strings.Builder
	sb.WriteString("\uFEFFsource,x0,x1,label\n")
	for i := range 40 {
		label := "no"
		if i%3 == 0 {
			label = "yes"
		}
		fmt.Fprintf(&sb, "%d,%d,%d,%s\n", i, i%7, (i*5)%11, label)
	}
	data := writeCSV(t, dir, "bom.csv", sb.String())
	model := filepath.Join(dir, "m.json")
	run(t, train, "-in", data, "-target", "label", "-rounds", "5", "-out", model)
	m, err := grove.LoadFile(model)
	if err != nil {
		t.Fatal(err)
	}
	if want := []string{"x0", "x1"}; !slices.Equal(m.FeatureNames, want) {
		t.Errorf("features %q, want %q", m.FeatureNames, want)
	}
	// the first column can be the target too
	first := writeCSV(t, dir, "first.csv", "\uFEFFlabel,x0\nyes,1\nno,2\nyes,3\nno,4\n")
	if _, err := capture(t, func() error {
		return train([]string{"-in", first, "-target", "label", "-rounds", "2", "-out", model})
	}); err != nil {
		t.Errorf("BOM on the target column: %v", err)
	}
}
