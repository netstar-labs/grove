package main

import (
	"os"
	"path/filepath"
	"testing"
)

// A write to stdout that fails at the final flush must come back as an error,
// not exit 0 with the output lost.
func TestPredictReportsFailedWrite(t *testing.T) {
	dir, model := whyFixture(t)
	// two rows: the output fits the csv.Writer buffer, so the only write to
	// stdout is the final flush
	small := filepath.Join(dir, "small.csv")
	if err := os.WriteFile(small, []byte("source,age,ips,noise\na,10,40,0.5\nb,500,3,0.1\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	closed, err := os.Create(filepath.Join(dir, "out.csv"))
	if err != nil {
		t.Fatal(err)
	}
	closed.Close() // every write to it fails
	old := os.Stdout
	os.Stdout = closed
	defer func() { os.Stdout = old }()
	err = predict([]string{"-model", model, "-in", small})
	os.Stdout = old
	if err == nil {
		t.Fatal("predict returned nil though its output could not be written")
	}
}
