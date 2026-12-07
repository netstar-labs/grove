package main

import (
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/netstar-labs/grove"
)

// cfLines is what the command must print for one row's answers, built from
// the library's result.
func cfLines(m *grove.Model, res *grove.CounterfactualResult) []string {
	var out []string
	for i, cf := range res.Found {
		var parts []string
		for _, ch := range cf.Changes {
			to := fmtNum(ch.To)
			if ch.To == math.Nextafter(ch.Lo, math.Inf(1)) {
				to = "just above " + fmtNum(ch.Lo)
			}
			parts = append(parts, ch.Name+" "+fmtNum(ch.From)+" -> "+to+" (any of "+span(ch.Lo, ch.Hi)+")")
		}
		st := ""
		if cf.Status != grove.Determined {
			st = "; status " + cf.Status.String()
		}
		p := "P(" + className(m, 1) + ")"
		if m.NumClass > 1 {
			p = "P"
		}
		out = append(out, fmt.Sprintf("  %d. cost %.4g: %s -> %s, %s = %.4f%s\n", i+1, cf.Cost, strings.Join(parts, " and "), className(m, cf.Class), p, cf.Score, st))
	}
	return out
}

func TestCounterfactualCommand(t *testing.T) {
	dir, model := whyFixture(t)
	held, review := filepath.Join(dir, "held.csv"), filepath.Join(dir, "review.csv")
	m, err := grove.LoadFile(model)
	if err != nil {
		t.Fatal(err)
	}
	f64 := func(v float64) *float64 { return &v }
	bad := slices.Index(m.Classes, "bad")
	cut3, _ := grove.Margin(0.3)
	shown := map[string]int{}
	for _, tc := range []struct {
		in   string
		args []string
		o    grove.CounterfactualOptions
	}{
		{held, []string{"-row", "1"}, grove.CounterfactualOptions{}},
		{held, []string{"-row", "2", "-fixed", "age", "-n", "2"}, grove.CounterfactualOptions{N: 2, Rules: map[int]grove.FeatureRule{0: {Fixed: true}}}},
		{held, []string{"-row", "3", "-down", "ips", "-min", "ips=10", "-weight", "age=3", "-features", "1"},
			grove.CounterfactualOptions{MaxFeatures: 1, Rules: map[int]grove.FeatureRule{1: {Dir: -1, Min: f64(10)}, 0: {Weight: 3}}}},
		{held, []string{"-row", "4", "-target", "bad", "-cut", "0.3", "-any-status"}, grove.CounterfactualOptions{Margin: cut3, Target: &bad, AllowUndetermined: true}},
		{review, []string{"-row", "1", "-down", "ips", "-max", "age=90"}, grove.CounterfactualOptions{Rules: map[int]grove.FeatureRule{1: {Dir: -1}, 0: {Max: f64(90)}}}},
		{review, []string{"-row", "1", "-up", "ips"}, grove.CounterfactualOptions{Rules: map[int]grove.FeatureRule{1: {Dir: 1}}}},
		{review, []string{"-row", "3", "-any-status", "-n", "10"}, grove.CounterfactualOptions{N: 10, AllowUndetermined: true}},
		{held, []string{"-row", "13"}, grove.CounterfactualOptions{}},
		{held, []string{"-row", "207", "-any-status"}, grove.CounterfactualOptions{AllowUndetermined: true}},
		{held, []string{"-row", "13", "-max-eval", "30"}, grove.CounterfactualOptions{MaxEval: 30}},
		{review, []string{"-row", "2", "-any-status"}, grove.CounterfactualOptions{AllowUndetermined: true}},
		{review, []string{"-row", "1", "-fixed", "age,ips"}, grove.CounterfactualOptions{Rules: map[int]grove.FeatureRule{0: {Fixed: true}, 1: {Fixed: true}}}},
	} {
		args := append([]string{"-model", model, "-in", tc.in}, tc.args...)
		out, err := capture(t, func() error { return counterfactual(args) })
		if err != nil {
			t.Fatalf("%v: %v", tc.args, err)
		}
		header, rows, _, _ := readCSV(tc.in)
		cols, _ := alignFeatures(header, m.FeatureNames)
		var ri int
		fmt.Sscan(tc.args[1], &ri)
		x, _ := featuresMissing(header, rows[ri-1], cols)
		o := tc.o
		if o.N == 0 {
			o.N = 5
		}
		want, err := m.Counterfactuals(x, o)
		if err != nil {
			t.Fatal(err)
		}
		if o.Rules != nil { // the rules must matter, or the test cannot see them read wrong
			free := o
			free.Rules = nil
			if loose, _ := m.Counterfactuals(x, free); fmt.Sprint(loose.Found) == fmt.Sprint(want.Found) {
				t.Errorf("fixture %v: the rules change nothing", tc.args)
			}
		}
		lines := cfLines(m, want)
		if len(lines) == 0 {
			msg := "no change to at most 2 feature(s) reaches any other class inside the training range and the rules\n"
			if !o.AllowUndetermined {
				msg = strings.Replace(msg, "\n", " (with evidence; -any-status relaxes that)\n", 1)
			}
			if !strings.Contains(out, msg) {
				t.Errorf("%v: library finds nothing, output:\n%s", tc.args, out)
			}
			shown["none"]++
		}
		for _, l := range lines {
			if !strings.Contains(out, l) {
				t.Errorf("%v: output lacks\n%s in\n%s", tc.args, l, out)
			}
			for _, k := range []string{"just above", " and ", "; status"} {
				if strings.Contains(l, k) {
					shown[k]++
				}
			}
		}
		if n := strings.Count(out, ". cost "); n != len(lines) {
			t.Errorf("%v: %d answers printed, library has %d", tc.args, n, len(lines))
		}
		done := "search complete: " + fmt.Sprint(want.Evaluated) + " changed rows scored\n"
		if !want.Complete {
			done = "search stopped after " + fmt.Sprint(want.Evaluated) + " changed rows scored; cheaper changes may exist\n"
			shown["stopped"]++
		}
		if !strings.Contains(out, done) {
			t.Errorf("%v: output lacks %q:\n%s", tc.args, done, out)
		}
	}
	for _, k := range []string{"none", "just above", " and ", "; status", "stopped"} {
		if shown[k] == 0 {
			t.Errorf("fixture: no answer shows %q (%v)", k, shown)
		}
	}
	// every selected row gets its block, a blank line apart; and one line
	// written out in full, so a format change made in cfLines too still shows
	out, _ := capture(t, func() error { return counterfactual([]string{"-model", model, "-in", review, "-any-status"}) })
	if golden := "  1. cost 0.08768: age 10 -> just above 97.5 (any of (97.5, 101.5]) -> benign, P(benign) = 0.5008\n"; !strings.Contains(out, golden) {
		t.Errorf("output lacks %q:\n%s", golden, out)
	}
	if !strings.Contains(out, "\n\nrow 2 (far): predicted ") || !strings.Contains(out, "\n\nrow 3 (gap): predicted ") {
		t.Errorf("all rows: output\n%s", out)
	}
}

func TestCounterfactualCommandErrors(t *testing.T) {
	dir, model := whyFixture(t)
	held, review := filepath.Join(dir, "held.csv"), filepath.Join(dir, "review.csv")
	for _, c := range []struct {
		args []string
		want string
	}{
		{[]string{"-row", "1", "-fixed", "nope"}, "no feature"},
		{[]string{"-row", "1", "-min", "age"}, "want name=number"},
		{[]string{"-row", "1", "-weight", "age=NaN"}, "want name=number"},
		{[]string{"-row", "1", "-target", "cat"}, "not one of the model's classes"},
		{[]string{"-row", "1", "-features", "3"}, "want 1 or 2"},
		{[]string{"-row", "1", "-features", "0"}, "want 1 or 2"},
		{[]string{"-row", "1", "-up", "age", "-down", "age"}, "age in both -up and -down"},
		{[]string{"-row", "1", "-fixed", "ips", "-up", "ips"}, "ips in both -fixed and -up"},
		{[]string{"-row", "1", "-target", "1"}, "not one of the model's classes"},         // a model with names takes names
		{[]string{"-in", review, "-row", "1", "-target", "bad"}, "must be another class"}, // fast is bad already
	} {
		args := append([]string{"-model", model, "-in", held}, c.args...)
		if _, err := capture(t, func() error { return counterfactual(args) }); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%v: err %v, want %q", c.args, err, c.want)
		}
	}
}

// A multiclass model prints P of the class reached, and -target takes a name.
func TestCounterfactualCommandMulticlass(t *testing.T) {
	dir := t.TempDir()
	rng := rand.New(rand.NewSource(3))
	var b strings.Builder
	b.WriteString("a,b,kind\n")
	for i := 0; i < 1500; i++ {
		a, c := rng.Float64(), rng.Float64()
		kind := "low"
		switch {
		case a > 0.6 && c > 0.5:
			kind = "high"
		case a > 0.6:
			kind = "mid"
		}
		fmt.Fprintf(&b, "%.3f,%.3f,%s\n", a, c, kind)
	}
	data, model := filepath.Join(dir, "d.csv"), filepath.Join(dir, "m.json")
	os.WriteFile(data, []byte(b.String()), 0o644)
	if _, err := capture(t, func() error {
		return train([]string{"-in", data, "-target", "kind", "-out", model, "-rounds", "30", "-depth", "3"})
	}); err != nil {
		t.Fatal(err)
	}
	m, _ := grove.LoadFile(model)
	header, rows, _, _ := readCSV(data)
	cols, _ := alignFeatures(header, m.FeatureNames)
	answers := 0
	for _, ri := range []int{1, 2, 3, 4} {
		x, _ := featuresMissing(header, rows[ri-1], cols)
		for _, target := range []string{"", "high"} {
			args := []string{"-model", model, "-in", data, "-row", fmt.Sprint(ri)}
			o := grove.CounterfactualOptions{N: 5}
			if target != "" {
				tg := slices.Index(m.Classes, target)
				if res, _ := m.Counterfactuals(x, grove.CounterfactualOptions{}); res.Class == tg {
					continue
				}
				args = append(args, "-target", target)
				o.Target = &tg
			}
			out, err := capture(t, func() error { return counterfactual(args) })
			if err != nil {
				t.Fatalf("%v: %v", args, err)
			}
			want, _ := m.Counterfactuals(x, o)
			for _, l := range cfLines(m, want) {
				answers++
				if !strings.Contains(out, l) {
					t.Errorf("%v: output lacks\n%s in\n%s", args, l, out)
				}
			}
		}
	}
	if answers == 0 {
		t.Error("fixture: no multiclass answers")
	}
}

// With -target over several rows, a row that is already in the target class
// gets a one-line note and the later rows still get their answers; it used to
// stop the whole run with "must be another class". A single selected row still
// refuses (TestCounterfactualCommandErrors).
func TestCounterfactualTargetSkipsRowsAlreadyThere(t *testing.T) {
	dir, model := whyFixture(t)
	rows := filepath.Join(dir, "mixed.csv")
	data := "source,age,ips,noise,label\nfar,5000,40,0.5,benign\nfast,10,40,0.5,bad\nfar2,4000,35,0.5,benign\n"
	if err := os.WriteFile(rows, []byte(data), 0o644); err != nil {
		t.Fatal(err)
	}
	out, err := capture(t, func() error {
		return counterfactual([]string{"-model", model, "-in", rows, "-target", "bad", "-any-status"})
	})
	if err != nil {
		t.Fatalf("a row already in the target class stopped the run: %v\n%s", err, out)
	}
	for _, want := range []string{"row 1 (far): predicted benign", "\n\nrow 2 (fast): already bad\n\n", "row 3 (far2): predicted benign"} {
		if !strings.Contains(out, want) {
			t.Errorf("output lacks %q:\n%s", want, out)
		}
	}
}
