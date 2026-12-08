package main

import (
	"fmt"
	"io"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/netstar-labs/grove"
)

// capture runs fn with stdout redirected and returns what it printed.
func capture(t *testing.T, fn func() error) (string, error) {
	t.Helper()
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	old := os.Stdout
	os.Stdout = w
	done := make(chan string)
	go func() {
		b, _ := io.ReadAll(r)
		done <- string(b)
	}()
	ferr := fn()
	w.Close()
	os.Stdout = old
	return <-done, ferr
}

// whyFixture writes a training CSV, a held-out CSV and a review CSV, and
// trains a model on the first.
func whyFixture(t *testing.T) (dir, model string) {
	t.Helper()
	dir = t.TempDir()
	rng := rand.New(rand.NewSource(9))
	write := func(name string, n int) {
		var b strings.Builder
		b.WriteString("source,age,ips,noise,label\n")
		for i := 0; i < n; i++ {
			age, ips := rng.Intn(1000), rng.Intn(50)
			lbl := "benign"
			if (age < 100 && ips > 20) || rng.Float64() < 0.03 {
				lbl = "bad"
			}
			fmt.Fprintf(&b, "%s%d,%d,%d,%.3f,%s\n", name, i, age, ips, rng.Float64(), lbl)
		}
		if err := os.WriteFile(filepath.Join(dir, name+".csv"), []byte(b.String()), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write("train", 2000)
	write("held", 800)
	review := "source,age,ips,noise,label\nfast,10,40,0.5,bad\nfar,5000,40,0.5,benign\ngap,10,,0.5,bad\n"
	if err := os.WriteFile(filepath.Join(dir, "review.csv"), []byte(review), 0o644); err != nil {
		t.Fatal(err)
	}
	model = filepath.Join(dir, "m.json")
	if _, err := capture(t, func() error {
		return train([]string{"-in", filepath.Join(dir, "train.csv"), "-target", "label", "-ignore", "source", "-out", model, "-rounds", "40", "-depth", "4"})
	}); err != nil {
		t.Fatal(err)
	}
	return dir, model
}

func TestWhyCommands(t *testing.T) {
	dir, model := whyFixture(t)
	review := filepath.Join(dir, "review.csv")
	cases := []struct {
		name string
		run  func() error
		want []string
	}{
		{"info", func() error { return info([]string{"-model", model}) },
			[]string{"(verified)", "trained:   2000 rows", "early stop off", "age"}},
		{"why", func() error { return why([]string{"-model", model, "-in", review}) },
			[]string{"row 1 (fast): predicted bad", "status: determined",
				"row 2 (far)", "status: outsideScope", "age = 5000: above training maximum",
				"row 3 (gap)", "status: unresolved", "ips = missing", "nearest flips"}},
		{"why one row", func() error { return why([]string{"-model", model, "-in", review, "-source", "fast", "-cut", "0.9"}) },
			[]string{"cut 0.9", "log-odds of benign"}},
		{"why with a margin", func() error { return why([]string{"-model", model, "-in", review, "-row", "3", "-margin", "0"}) },
			[]string{"cut at log-odds 0", "status: unresolved"}},
		{"sweep", func() error {
			return sweep([]string{"-model", model, "-in", review, "-row", "1", "-feature", "ips"})
		}, []string{"ips for row 1 (value 40)", "training range [0, 49]", "<- this row", "* class changes", "missing"}},
		{"tune held-out", func() error {
			return tune([]string{"-model", model, "-in", filepath.Join(dir, "held.csv"), "-target", "label"})
		}, []string{"in-sample check: no training rows found", "best cut for f1", "at 0.5, for comparison", "calibration (Brier"}},
		{"tune on training rows", func() error {
			return tune([]string{"-model", model, "-in", filepath.Join(dir, "train.csv"), "-target", "label", "-metric", "cost", "-fp-cost", "5"})
		}, []string{"WARNING: these are exactly the training rows", "best cut for cost"}},
		{"eval warns", func() error {
			return eval([]string{"-model", model, "-in", filepath.Join(dir, "train.csv"), "-target", "label"})
		}, []string{"WARNING: these are exactly the training rows", "accuracy:"}},
		{"predict -assess", func() error {
			return predict([]string{"-model", model, "-in", filepath.Join(dir, "held.csv"), "-assess"})
		}, []string{"source,predicted,probability,status", ",determined"}},
	}
	for _, c := range cases {
		out, err := capture(t, c.run)
		if err != nil {
			t.Fatalf("%s: %v\n%s", c.name, err, out)
		}
		for _, w := range c.want {
			if !strings.Contains(out, w) {
				t.Errorf("%s: output lacks %q:\n%s", c.name, w, out)
			}
		}
	}
}

func TestWhyCommandErrors(t *testing.T) {
	dir, model := whyFixture(t)
	review := filepath.Join(dir, "review.csv")
	bad := []struct {
		name string
		run  func() error
		want string
	}{
		{"row and source", func() error { return why([]string{"-model", model, "-in", review, "-row", "1", "-source", "fast"}) }, "not both"},
		{"row out of range", func() error { return why([]string{"-model", model, "-in", review, "-row", "9"}) }, "out of range"},
		{"unknown source", func() error { return why([]string{"-model", model, "-in", review, "-source", "nope"}) }, "no row has source"},
		{"sweep needs one row", func() error { return sweep([]string{"-model", model, "-in", review, "-feature", "ips"}) }, "exactly one row"},
		{"sweep unknown feature", func() error { return sweep([]string{"-model", model, "-in", review, "-row", "1", "-feature", "zz"}) }, "no feature"},
		{"bad cut", func() error { return why([]string{"-model", model, "-in", review, "-cut", "1.5"}) }, "not in (0,1)"},
		{"bad margin", func() error { return why([]string{"-model", model, "-in", review, "-margin", "NaN"}) }, "not a number"},
		{"tune unknown label", func() error { return tune([]string{"-model", model, "-in", review, "-target", "source"}) }, "not one of the model's classes"},
	}
	for _, c := range bad {
		_, err := capture(t, c.run)
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: err %v, want %q", c.name, err, c.want)
		}
	}
	// a model file edited by hand fails its hash check
	b, _ := os.ReadFile(model)
	edited := strings.Replace(string(b), `"learning_rate": 0.1`, `"learning_rate": 0.2`, 1)
	if edited == string(b) {
		t.Fatal("fixture: learning_rate not found to edit")
	}
	os.WriteFile(model, []byte(edited), 0o644)
	if _, err := capture(t, func() error { return info([]string{"-model", model}) }); err == nil || !strings.Contains(err.Error(), "hash mismatch") {
		t.Errorf("edited model: err %v, want a hash mismatch", err)
	}
}

// why prints the contributions of the method asked for: SHAP's by default,
// Explain's with -method saabas, each line as the library computes it.
func TestWhyMethod(t *testing.T) {
	dir, model := whyFixture(t)
	review := filepath.Join(dir, "review.csv")
	m, err := grove.LoadFile(model)
	if err != nil {
		t.Fatal(err)
	}
	header, rows, _, _ := readCSV(review)
	cols, _ := alignFeatures(header, m.FeatureNames)
	differ := 0
	for _, method := range []string{"", "saabas", "shap"} {
		args := []string{"-model", model, "-in", review, "-row", "1"}
		if method != "" {
			args = append(args, "-method", method)
		}
		out, err := capture(t, func() error { return why(args) })
		if err != nil {
			t.Fatal(err)
		}
		x, _ := featuresMissing(header, rows[0], cols)
		explain, head := m.SHAP, "why (Shapley values, log-odds of benign: "
		if method == "saabas" {
			explain, head = m.Explain, "why (log-odds of benign: "
		}
		e, _ := explain(x, 0)
		if want := fmt.Sprintf("%sbias %s, total %s):\n", head, fmtSigned(e.Bias), fmtSigned(e.Raw)); !strings.Contains(out, want) {
			t.Errorf("method %q: output lacks %q:\n%s", method, want, out)
		}
		for _, c := range e.Contribs {
			if want := fmt.Sprintf("  %9s  %s = %s\n", fmtSigned(c.Delta), c.Name, fmtNum(c.Value)); !strings.Contains(out, want) {
				t.Errorf("method %q: output lacks %q:\n%s", method, want, out)
			}
		}
		if s, _ := m.Explain(x, 0); method != "saabas" && fmt.Sprint(s.Contribs) != fmt.Sprint(e.Contribs) {
			differ++ // the two methods disagree here, so the test can tell them apart
		}
	}
	if differ == 0 {
		t.Error("fixture: Saabas and SHAP agree on this row")
	}
	if _, err := capture(t, func() error { return why([]string{"-model", model, "-in", review, "-method", "lime"}) }); err == nil || !strings.Contains(err.Error(), "want shap or saabas") {
		t.Errorf("-method lime: %v", err)
	}
}

// A model that declares millions of features lists the named ones and those
// with gain, and says how many it left out; a model whose every feature is
// named lists them all.
func TestInfoOmitsUnnamedZeroGainFeatures(t *testing.T) {
	dir := t.TempDir()
	var sb strings.Builder
	sb.WriteString("a,b,label\n")
	for i := range 60 {
		lbl := "no"
		if i%2 == 0 {
			lbl = "yes"
		}
		fmt.Fprintf(&sb, "%d,%d,%s\n", i%2*10+i%3, i%5, lbl)
	}
	data := writeCSV(t, dir, "d.csv", sb.String())
	path := filepath.Join(dir, "m.json")
	out := run(t, train, "-in", data, "-target", "label", "-rounds", "4", "-out", path)
	if !strings.Contains(out, "top features") {
		t.Fatal(out)
	}
	m, err := grove.LoadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if out := run(t, info, "-model", path); strings.Contains(out, "not listed") || !strings.Contains(out, "\na ") || !strings.Contains(out, "\nb ") {
		t.Errorf("a fully named model must list every feature, with no footer:\n%s", out)
	}

	m.NumFeature, m.Ranges = 5000, nil // declared, never named, never split on
	wide := filepath.Join(dir, "wide.json")
	if err := m.SaveFile(wide); err != nil {
		t.Fatal(err)
	}
	out = run(t, info, "-model", wide)
	if n := strings.Count(out, "\n"); n > 20 {
		t.Errorf("info printed %d lines for a model with 5000 declared features:\n%.600s", n, out)
	}
	if want := "(4998 features with no name and zero gain not listed)\n"; !strings.Contains(out, want) {
		t.Errorf("info lacks %q:\n%.600s", want, out)
	}
}
