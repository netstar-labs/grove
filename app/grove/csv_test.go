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

// Two columns with one name cannot be told apart by name, so every command
// that reads a CSV refuses the file instead of using the first one.
func TestReadCSVRejectsDuplicateColumn(t *testing.T) {
	dir := t.TempDir()
	var sb strings.Builder
	sb.WriteString("a,a,label\n")
	for i := range 40 {
		label := "no"
		if i%2 == 0 {
			label = "yes"
		}
		fmt.Fprintf(&sb, "%d,%d,%s\n", i%5, i%2, label)
	}
	data := writeCSV(t, dir, "dup.csv", sb.String())
	model := filepath.Join(dir, "m.json")
	good := writeCSV(t, dir, "good.csv", "a,b,label\n1,0,no\n2,1,yes\n3,0,no\n4,1,yes\n5,0,no\n6,1,yes\n")
	run(t, train, "-in", good, "-target", "label", "-rounds", "3", "-out", model)

	want := `duplicate column "a" in header`
	for name, call := range map[string]func() error{
		"train": func() error {
			return train([]string{"-in", data, "-target", "label", "-out", model})
		},
		"eval": func() error {
			return eval([]string{"-model", model, "-in", data, "-target", "label"})
		},
		"predict": func() error {
			return predict([]string{"-model", model, "-in", data})
		},
	} {
		if _, err := capture(t, call); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s: error %v, want %q", name, err, want)
		}
	}
}

// Label cells are trimmed like every other cell: "neg " and "neg" are one
// class, and a blank label is an error, not a class named "".
func TestLabelsAreTrimmed(t *testing.T) {
	dir := t.TempDir()
	body := func(neg, blankAt string) string {
		var sb strings.Builder
		sb.WriteString("x0,x1,label\n")
		for i := range 60 {
			label := "pos"
			if i%3 != 0 {
				label = "neg"
				if i%2 == 0 {
					label = neg
				}
			}
			if blankAt != "" && i == 7 {
				label = blankAt
			}
			fmt.Fprintf(&sb, "%d,%d,%s\n", i%3*10+i%4, i%5, label)
		}
		return sb.String()
	}
	spaced := writeCSV(t, dir, "spaced.csv", body(" neg ", ""))
	blank := writeCSV(t, dir, "blank.csv", body("neg", "  "))
	model := filepath.Join(dir, "m.json")

	out := run(t, train, "-in", spaced, "-target", "label", "-rounds", "10", "-out", model)
	if !strings.Contains(out, "2 classes [neg pos]") {
		t.Errorf("train on padded labels:\n%s", out)
	}
	out = run(t, eval, "-model", model, "-in", spaced, "-target", "label")
	if !strings.Contains(out, "  neg→") || strings.Contains(out, "neg →") {
		t.Errorf("eval on padded labels:\n%s", out)
	}
	run(t, tune, "-model", model, "-in", spaced, "-target", "label")
	cal := filepath.Join(dir, "c.json")
	run(t, calibrate, "-model", model, "-in", spaced, "-target", "label", "-out", cal)
	run(t, coverage, "-model", cal, "-in", spaced, "-target", "label")

	want := `line 9: column "label": empty; every row needs a label`
	for name, call := range map[string]func() error{
		"train":    func() error { return train([]string{"-in", blank, "-target", "label", "-out", model}) },
		"eval":     func() error { return eval([]string{"-model", model, "-in", blank, "-target", "label"}) },
		"tune":     func() error { return tune([]string{"-model", model, "-in", blank, "-target", "label"}) },
		"coverage": func() error { return coverage([]string{"-model", cal, "-in", blank, "-target", "label"}) },
		"calibrate": func() error {
			return calibrate([]string{"-model", model, "-in", blank, "-target", "label", "-out", filepath.Join(dir, "d.json")})
		},
	} {
		if _, err := capture(t, call); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s on a blank label: error %v, want %q", name, err, want)
		}
	}
}

// An error names the line of the file, not the record's position. The file
// below has a blank line and a quoted cell that spans two lines before the bad
// row, so the bad row is on line 7 although it is the fourth data record.
func TestErrorLinesAreFileLines(t *testing.T) {
	dir := t.TempDir()
	// file builds the CSV: the bad row is the last line, line 7.
	file := func(name, bad string) string {
		return writeCSV(t, dir, name, "x0,x1,note,label\n"+
			"1,1,a,no\n"+
			"\n"+
			"2,2,\"two\nlines\",yes\n"+
			"3,3,c,no\n"+
			bad+"\n")
	}
	model := filepath.Join(dir, "m.json")
	cal := filepath.Join(dir, "c.json")
	good := writeCSV(t, dir, "good.csv", "x0,x1,note,label\n1,1,a,no\n2,2,b,yes\n3,3,c,no\n4,4,d,yes\n5,5,e,no\n6,6,f,yes\n7,7,g,no\n8,8,h,yes\n")
	run(t, train, "-in", good, "-target", "label", "-rounds", "3", "-ignore", "note", "-out", model)
	run(t, calibrate, "-model", model, "-in", good, "-target", "label", "-out", cal)

	feat := file("feat.csv", "abc,4,d,yes")
	empty := file("empty.csv", "4,4,d, ")
	group := file("group.csv", "4,4,,yes")
	weight := file("weight.csv", "4,-1,d,yes")
	foreign := file("foreign.csv", "4,4,d,weird")
	// a model with no class names makes eval read the labels from the data
	m, err := grove.LoadFile(model)
	if err != nil {
		t.Fatal(err)
	}
	m.Classes = nil
	bare := filepath.Join(dir, "bare.json")
	if err := m.SaveFile(bare); err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		name string
		call func() error
		want string
	}{
		{"eval feature, no class names", func() error { return eval([]string{"-model", bare, "-in", feat, "-target", "label"}) }, `line 7: column "x0"`},
		{"train feature", func() error {
			return train([]string{"-in", feat, "-target", "label", "-ignore", "note", "-out", model})
		}, `line 7: column "x0": "abc" is not numeric`},
		{"train label", func() error {
			return train([]string{"-in", empty, "-target", "label", "-ignore", "note", "-out", model})
		}, `line 7: column "label": empty`},
		{"train group", func() error {
			return train([]string{"-in", group, "-target", "label", "-earlystop", "2", "-valgroup", "note", "-out", model})
		}, `line 7: column "note": empty`},
		{"train weight", func() error {
			return train([]string{"-in", weight, "-target", "label", "-ignore", "note", "-rowweight", "x1", "-out", model})
		}, `line 7: column "x1": "-1" is not a finite weight`},
		{"predict feature", func() error { return predict([]string{"-model", model, "-in", feat}) }, `line 7: column "x0"`},
		{"eval feature", func() error { return eval([]string{"-model", model, "-in", feat, "-target", "label"}) }, `line 7: column "x0"`},
		{"eval label", func() error { return eval([]string{"-model", model, "-in", empty, "-target", "label"}) }, `line 7: column "label": empty`},
		{"eval foreign label", func() error { return eval([]string{"-model", model, "-in", foreign, "-target", "label"}) }, `line 7: label "weird"`},
		{"tune feature", func() error { return tune([]string{"-model", model, "-in", feat, "-target", "label"}) }, `line 7: column "x0"`},
		{"coverage foreign label", func() error { return coverage([]string{"-model", cal, "-in", foreign, "-target", "label"}) }, `line 7: label "weird"`},
	} {
		if _, err := capture(t, c.call); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: error %v, want %q", c.name, err, c.want)
		}
	}
}
