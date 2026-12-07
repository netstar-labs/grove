package main

import (
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/netstar-labs/grove"
)

// A model's NumClass and len(Classes) are not the same invariant — nothing
// enforces that a stored model's Classes list actually has NumClass entries
// (e.g. trained/loaded over the network via pkg/serve.Train, which sets
// m.Classes = req.Classes with no length check against NumClass). eval()
// must not assume a predicted class index is always a valid index into
// classes just because Classes is non-empty.
func TestEvalHandlesShortClassesList(t *testing.T) {
	X := make([][]float64, 0, 90)
	y := make([]float64, 0, 90)
	for _, v := range []float64{0, 1, 2} {
		for i := 0; i < 30; i++ {
			X = append(X, []float64{v + float64(i%3)*0.01})
			y = append(y, v)
		}
	}
	m, err := grove.Fit(X, y, grove.Params{Objective: grove.Multiclass, NumClass: 3, Rounds: 60, MaxDepth: 4})
	if err != nil {
		t.Fatal(err)
	}
	if cls := m.PredictClass([]float64{2}); cls != 2 {
		t.Fatalf("setup: expected class 2 for x=2, got %d", cls)
	}
	m.FeatureNames = []string{"x"}
	// Deliberately short: NumClass is 3, but only 2 names stored — the exact
	// mismatch that made pIdx (== predIdx == 2) run off the end of the
	// nC == len(classes) == 2 sized tp/fp/fn/support slices.
	m.Classes = []string{"cat", "dog"}

	dir := t.TempDir()
	modelPath := filepath.Join(dir, "model.json")
	if err := m.SaveFile(modelPath); err != nil {
		t.Fatal(err)
	}

	csvPath := filepath.Join(dir, "eval.csv")
	// x=2 predicts class 2 (verified above), but the actual label given here
	// is "cat" (class 0, present in the truncated Classes) — a genuine
	// misclassification landing on the class index that isn't in Classes.
	csv := "x,label\n" + strconv.Itoa(2) + ",cat\n0,cat\n1,dog\n"
	if err := os.WriteFile(csvPath, []byte(csv), 0o644); err != nil {
		t.Fatal(err)
	}

	if err := eval([]string{"-model", modelPath, "-in", csvPath, "-target", "label"}); err != nil {
		t.Fatalf("eval returned an error (want a clean report, not a panic or error): %v", err)
	}
}

// eval scores class labels; on a regression model it used to print an
// accuracy of 0 and a table row per distinct value, and exit 0.
func TestEvalRefusesRegressionModel(t *testing.T) {
	dir, model := whyFixture(t)
	X, y := make([][]float64, 200), make([]float64, 200)
	for i := range X {
		X[i], y[i] = []float64{float64(i), float64(i % 7)}, float64(i)
	}
	rm, err := grove.Fit(X, y, grove.Params{Objective: grove.Regression, Rounds: 5})
	if err != nil {
		t.Fatal(err)
	}
	rm.FeatureNames = []string{"age", "ips"}
	rmodel := filepath.Join(filepath.Dir(model), "reg.json")
	if err := rm.SaveFile(rmodel); err != nil {
		t.Fatal(err)
	}
	out, err := capture(t, func() error {
		return eval([]string{"-model", rmodel, "-in", filepath.Join(dir, "held.csv"), "-target", "label"})
	})
	if err == nil || !strings.Contains(err.Error(), "regression") {
		t.Errorf("eval on a regression model: err %v, want it to name regression", err)
	}
	if out != "" {
		t.Errorf("eval on a regression model printed\n%s", out)
	}
}

// A row whose label is not one of the model's classes used to be skipped for
// the scores but still counted in n, so log loss was divided by too many rows.
// eval refuses it, as tune, calibrate and coverage do; a model that stores no
// class names still takes its labels from the data.
func TestEvalLabelsOutsideClasses(t *testing.T) {
	dir, model := whyFixture(t)
	odd := filepath.Join(dir, "odd.csv")
	if err := os.WriteFile(odd, []byte("source,age,ips,noise,label\na,10,40,0.5,bad\nb,500,3,0.1,benign\nc,20,30,0.2,weird\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	out, err := capture(t, func() error { return eval([]string{"-model", model, "-in", odd, "-target", "label"}) })
	if err == nil || !strings.Contains(err.Error(), `line 4: label "weird" is not one of the model's classes`) {
		t.Errorf("eval with a foreign label: err %v, want line 4 and the label named", err)
	}
	if out != "" {
		t.Errorf("eval with a foreign label printed\n%s", out)
	}

	m, err := grove.LoadFile(model)
	if err != nil {
		t.Fatal(err)
	}
	m.Classes = nil
	bare := filepath.Join(dir, "bare.json")
	if err := m.SaveFile(bare); err != nil {
		t.Fatal(err)
	}
	out, err = capture(t, func() error { return eval([]string{"-model", bare, "-in", odd, "-target", "label"}) })
	if err != nil || !strings.Contains(out, "weird") {
		t.Errorf("eval of a model without class names: err %v, output\n%s", err, out)
	}
}

// A model whose class names repeat (only a hand-made model file can) made eval
// map a name to its first index, so a correct prediction of the second class
// counted as a false positive and a false negative. eval refuses the model and
// names the repeated class.
func TestEvalRefusesRepeatedClassNames(t *testing.T) {
	X := make([][]float64, 60)
	y := make([]float64, 60)
	for i := range X {
		X[i], y[i] = []float64{float64(i)}, float64(i/30)
	}
	m, err := grove.Fit(X, y, grove.Params{Objective: grove.Binary, Rounds: 20, MaxDepth: 3})
	if err != nil {
		t.Fatal(err)
	}
	m.FeatureNames = []string{"x"}
	m.Classes = []string{"a", "a"}
	dir := t.TempDir()
	model := filepath.Join(dir, "dup.json")
	if err := m.SaveFile(model); err != nil {
		t.Fatal(err)
	}
	data := writeCSV(t, dir, "d.csv", "x,label\n1,a\n5,a\n40,a\n50,a\n")
	out, err := capture(t, func() error { return eval([]string{"-model", model, "-in", data, "-target", "label"}) })
	if want := `model class name "a" appears more than once`; err == nil || !strings.Contains(err.Error(), want) {
		t.Errorf("eval of a model with a repeated class name: err %v, want %q\noutput:\n%s", err, want, out)
	}
	if err != nil && out != "" {
		t.Errorf("eval printed before refusing:\n%s", out)
	}
}
