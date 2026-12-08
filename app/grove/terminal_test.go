package main

import (
	"encoding/csv"
	"errors"
	"fmt"
	"math/rand"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"unicode"
	"unicode/utf8"
)

func TestTermSafe(t *testing.T) {
	for _, c := range []struct{ in, want string }{
		{"plain", "plain"},
		{"héllo 世界 ✓", "héllo 世界 ✓"},
		{"a\x1b]0;title\x07b", "a\uFFFD]0;title\uFFFDb"},
		{"tab\there\nnewline\r", "tab\uFFFDhere\uFFFDnewline\uFFFD"},
		{"del\x7f", "del\uFFFD"},
		{"c1\u0085\u009b", "c1\uFFFD\uFFFD"}, // U+0085 and U+009B, the one-character CSI
		{"bad\xffutf8", "bad\uFFFDutf8"},
		{"", ""},
	} {
		if got := termSafe(c.in); got != c.want {
			t.Errorf("termSafe(%q) = %q, want %q", c.in, got, c.want)
		}
	}
}

func TestSheetSafe(t *testing.T) {
	for _, c := range []struct{ in, want string }{
		{"", ""},
		{"fast", "fast"},
		{"=1+1", "'=1+1"},
		{`=HYPERLINK("http://x","y")`, `'=HYPERLINK("http://x","y")`},
		{"+1", "'+1"},
		{"@SUM(A1)", "'@SUM(A1)"},
		{"\t1", "'\t1"},
		{"\r1", "'\r1"},
		{"-2+3", "'-2+3"},
		{"-cmd", "'-cmd"},
		{"-", "'-"},
		{"-5", "-5"},
		{"-0.25", "-0.25"},
		{"-1e-3", "-1e-3"},
		{"a=b", "a=b"},
		{"5", "5"},
	} {
		if got := sheetSafe(c.in); got != c.want {
			t.Errorf("sheetSafe(%q) = %q, want %q", c.in, got, c.want)
		}
	}
}

func TestErrLineIsTerminalSafe(t *testing.T) {
	got := errLine(errors.New("grove: model feature \"x\" or " + "x\x1b]0;pwn\x07"))
	if want := "grove: model feature \"x\" or x\uFFFD]0;pwn\uFFFD"; got != want {
		t.Errorf("errLine = %q, want %q", got, want)
	}
}

// noControl fails the test for any control character in out but newline, the
// line break the commands print themselves, or for invalid UTF-8.
func noControl(t *testing.T, name, out string) {
	t.Helper()
	if !utf8.ValidString(out) {
		t.Errorf("%s: output is not valid UTF-8: %q", name, out)
	}
	for _, r := range out {
		if r != '\n' && unicode.IsControl(r) {
			t.Errorf("%s: output has control character %U: %q", name, r, out)
			return
		}
	}
}

// crafted names: ESC sequences in a feature name and a class name, a C1 control,
// and a class name that is a formula.
const (
	craftedF0 = "f0\x1b]0;pwned\x07"
	craftedF1 = "f1\u009b2J"
	craftedC0 = "=HYPERLINK(\"http://x\",\"y\")\x1b[31m"
	craftedC1 = "n\x1b[2Jo"
)

// craftedFixture trains a binary model whose feature and class names come from
// a CSV and carry control characters, and writes a review CSV whose source
// cells are spreadsheet formulas.
func craftedFixture(t *testing.T) (dir, model, review string) {
	t.Helper()
	dir = t.TempDir()
	rng := rand.New(rand.NewSource(3))
	var b strings.Builder
	w := csv.NewWriter(&b)
	w.Write([]string{"source", craftedF0, craftedF1, "label"})
	for i := range 120 {
		a, c := rng.Float64(), rng.Float64()
		lbl := craftedC0
		if a > 0.5 {
			lbl = craftedC1
		}
		w.Write([]string{strconv.Itoa(i), fmt.Sprintf("%.3f", a), fmt.Sprintf("%.3f", c), lbl})
	}
	w.Flush()
	data := writeCSV(t, dir, "train.csv", b.String())
	model = filepath.Join(dir, "m.json")
	out := run(t, train, "-in", data, "-target", "label", "-ignore", "source", "-out", model, "-rounds", "8", "-depth", "3")
	noControl(t, "train", out)

	b.Reset()
	w = csv.NewWriter(&b)
	w.Write([]string{"source", craftedF0, craftedF1, "label"})
	for _, src := range []string{"=1+1", "-5", "-2+3", "+1", "@SUM(1)", "\x1b[2Jx", "ok"} {
		w.Write([]string{src, "0.9", "0.5", craftedC1})
	}
	w.Write([]string{"low", "0.1", "0.5", craftedC0}) // predicted as the class named like a formula
	w.Flush()
	review = writeCSV(t, dir, "review.csv", b.String())
	return dir, model, review
}

// A name from a model file or a CSV is printed with its control characters
// replaced, by every command that prints one.
func TestCommandsPrintNoControlCharacters(t *testing.T) {
	dir, model, review := craftedFixture(t)
	data := filepath.Join(dir, "train.csv")
	cases := map[string][]string{
		"info":             {"info", "-model", model},
		"why":              {"why", "-model", model, "-in", review},
		"sweep":            {"sweep", "-model", model, "-in", review, "-row", "1", "-feature", craftedF0},
		"counterfactual":   {"counterfactual", "-model", model, "-in", review},
		"eval":             {"eval", "-model", model, "-in", review, "-target", "label"},
		"tune":             {"tune", "-model", model, "-in", data, "-target", "label"},
		"predict -assess":  {"predict", "-model", model, "-in", review, "-assess"},
		"calibrate":        {"calibrate", "-model", model, "-in", data, "-target", "label", "-out", filepath.Join(dir, "c.json")},
		"info calibrated":  {"info", "-model", filepath.Join(dir, "c.json")},
		"coverage":         {"coverage", "-model", filepath.Join(dir, "c.json"), "-in", data, "-target", "label"},
		"predict -set":     {"predict", "-model", filepath.Join(dir, "c.json"), "-in", review, "-set"},
		"why calibrated":   {"why", "-model", filepath.Join(dir, "c.json"), "-in", review, "-row", "1"},
		"counterfactual 2": {"counterfactual", "-model", model, "-in", review, "-target", craftedC0},
	}
	cmds := map[string]func([]string) error{
		"info": info, "why": why, "sweep": sweep, "counterfactual": counterfactual, "eval": eval,
		"tune": tune, "predict": predict, "calibrate": calibrate, "coverage": coverage,
	}
	for _, name := range []string{"info", "why", "sweep", "counterfactual", "eval", "tune", "predict -assess", "calibrate", "info calibrated", "coverage", "predict -set", "why calibrated", "counterfactual 2"} {
		args := cases[name]
		out, err := capture(t, func() error { return cmds[args[0]](args[1:]) })
		if err != nil {
			t.Errorf("%s: %v\n%s", name, err, out)
			continue
		}
		noControl(t, name, out)
	}
	out, _ := capture(t, func() error { return info([]string{"-model", model}) })
	for _, want := range []string{"f0\uFFFD]0;pwned\uFFFD", "n\uFFFD[2Jo"} {
		if !strings.Contains(out, want) {
			t.Errorf("info lacks %q:\n%s", want, out)
		}
	}
}

// predict's CSV cells that are text never open as a formula, and its numbers
// and numeric IDs are left alone.
func TestPredictCSVHasNoFormulas(t *testing.T) {
	_, model, review := craftedFixture(t)
	out, err := capture(t, func() error { return predict([]string{"-model", model, "-in", review, "-assess"}) })
	if err != nil {
		t.Fatal(err)
	}
	noControl(t, "predict", out)
	recs, err := csv.NewReader(strings.NewReader(out)).ReadAll()
	if err != nil {
		t.Fatal(err)
	}
	wantSrc := []string{"'=1+1", "-5", "'-2+3", "'+1", "'@SUM(1)", "\uFFFD[2Jx", "ok", "low"}
	if len(recs) != 1+len(wantSrc) {
		t.Fatalf("%d records, want %d:\n%s", len(recs), 1+len(wantSrc), out)
	}
	for i, want := range wantSrc {
		r := recs[1+i]
		if r[0] != want {
			t.Errorf("row %d: source %q, want %q", i+1, r[0], want)
		}
		if p, err := strconv.ParseFloat(r[2], 64); err != nil || p < 0 || p > 1 {
			t.Errorf("row %d: probability %q is not a number in [0,1]", i+1, r[2])
		}
		if strings.ContainsAny(r[1][:1], "=+-@") {
			t.Errorf("row %d: predicted %q starts like a formula", i+1, r[1])
		}
	}
	if got, want := recs[len(wantSrc)][1], "'=HYPERLINK(\"http://x\",\"y\")\uFFFD[31m"; got != want {
		t.Errorf("predicted %q, want %q", got, want)
	}
}
