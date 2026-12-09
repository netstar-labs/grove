package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestOutputIsNotAnInput: a command refuses to write over a file it reads,
// before it does any work, and leaves that file as it was. A hard link or a
// symlink to the input is the same file. calibrate may still write over its
// -model, its documented default.
func TestOutputIsNotAnInput(t *testing.T) {
	_, model, held, _ := conformalFixture(t)
	dir := filepath.Dir(model)
	review := filepath.Join(dir, "review.csv")
	trainCSV := filepath.Join(dir, "train.csv")
	link := filepath.Join(t.TempDir(), "link.json")
	if err := os.Symlink(model, link); err != nil {
		t.Fatal(err)
	}
	hard := filepath.Join(dir, "hard.csv")
	if err := os.Link(trainCSV, hard); err != nil {
		t.Fatal(err)
	}
	cases := []struct {
		name string
		run  func() error
		file string // the input that must survive
		want string // the flag the error names
	}{
		{"viz -o model", func() error { return vizCmd([]string{"-model", model, "-o", model}) }, model, "-model"},
		{"viz -o symlink to model", func() error { return vizCmd([]string{"-model", model, "-o", link}) }, model, "-model"},
		{"viz row -o in", func() error {
			return vizCmd([]string{"-model", model, "-in", review, "-row", "1", "-o", review, "-sweeps", "0"})
		}, review, "-in"},
		{"viz page -o in", func() error { return vizCmd([]string{"-model", model, "-in", review, "-o", review}) }, review, "-in"},
		{"train -out in", func() error { return train([]string{"-in", trainCSV, "-target", "label", "-out", trainCSV}) }, trainCSV, "-in"},
		{"train -out hard link to in", func() error {
			return train([]string{"-in", trainCSV, "-target", "label", "-out", hard})
		}, trainCSV, "-in"},
		{"calibrate -out in", func() error {
			return calibrate([]string{"-model", model, "-in", held, "-target", "label", "-out", held})
		}, held, "-in"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			before, err := os.ReadFile(c.file)
			if err != nil {
				t.Fatal(err)
			}
			err = c.run()
			if err == nil || !strings.Contains(err.Error(), "is the "+c.want+" file") {
				t.Errorf("err = %v, want a refusal naming %s", err, c.want)
			}
			after, err := os.ReadFile(c.file)
			if err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(before, after) {
				t.Errorf("%s was changed", c.file)
			}
		})
	}

	// calibrate over its own -model, by default and by -out, still works.
	for _, args := range [][]string{
		{"-model", model, "-in", held, "-target", "label"},
		{"-model", model, "-in", held, "-target", "label", "-out", model},
	} {
		if err := calibrate(args); err != nil {
			t.Errorf("calibrate %v: %v", args, err)
		}
	}
	// A new file, and stdout, are not inputs.
	if err := vizCmd([]string{"-model", model, "-o", filepath.Join(t.TempDir(), "page.html")}); err != nil {
		t.Errorf("viz to a new file: %v", err)
	}
}
