package main

import (
	"encoding/csv"
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/netstar-labs/grove"
)

// conformalFixture adds a test CSV, drawn like the fixture's held-out rows,
// so calibration (held.csv) and testing (test.csv) use different rows.
func conformalFixture(t *testing.T) (dir, model, held, test string) {
	t.Helper()
	dir, model = whyFixture(t)
	rng := rand.New(rand.NewSource(10))
	var b strings.Builder
	b.WriteString("source,age,ips,noise,label\n")
	for i := 0; i < 1200; i++ {
		age, ips := rng.Intn(1000), rng.Intn(50)
		lbl := "benign"
		if (age < 100 && ips > 20) || rng.Float64() < 0.03 {
			lbl = "bad"
		}
		fmt.Fprintf(&b, "test%d,%d,%d,%.3f,%s\n", i, age, ips, rng.Float64(), lbl)
	}
	test = filepath.Join(dir, "test.csv")
	if err := os.WriteFile(test, []byte(b.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	return dir, model, filepath.Join(dir, "held.csv"), test
}

// rowsOf reads a labelled CSV the way the commands do.
func rowsOf(t *testing.T, m *grove.Model, path string) ([][]float64, []float64) {
	t.Helper()
	header, rows, lines, err := readCSV(path)
	if err != nil {
		t.Fatal(err)
	}
	cols, err := alignFeatures(header, m.FeatureNames)
	if err != nil {
		t.Fatal(err)
	}
	X, y, err := labelled(m, header, rows, lines, cols, "label")
	if err != nil {
		t.Fatal(err)
	}
	return X, y
}

func TestConformalCommands(t *testing.T) {
	dir, model, held, test := conformalFixture(t)
	m0, err := grove.LoadFile(model)
	if err != nil {
		t.Fatal(err)
	}

	// -out elsewhere leaves the model alone
	other := filepath.Join(dir, "other.json")
	out, err := capture(t, func() error {
		return calibrate([]string{"-model", model, "-in", held, "-target", "label", "-alpha", "0.2", "-mode", "marginal", "-out", other})
	})
	if err != nil {
		t.Fatalf("calibrate marginal: %v\n%s", err, out)
	}
	for _, w := range []string{"mode marginal", "every class", "marginal: a rare class", "wrote " + other} {
		if !strings.Contains(out, w) {
			t.Errorf("calibrate marginal: output lacks %q:\n%s", w, out)
		}
	}
	if m, _ := grove.LoadFile(model); m.Conformal != nil {
		t.Error("calibrate -out wrote the calibration into -model too")
	}

	// default: alpha 0.1, mode class, written back to -model
	out, err = capture(t, func() error { return calibrate([]string{"-model", model, "-in", held, "-target", "label"}) })
	if err != nil {
		t.Fatalf("calibrate: %v\n%s", err, out)
	}
	m, err := grove.LoadFile(model)
	if err != nil {
		t.Fatal(err)
	}
	cX, cy := rowsOf(t, m0, held)
	want, err := m0.Calibrate(cX, cy, 0.1, grove.ConformalByClass)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(m.Conformal, want) {
		t.Errorf("saved calibration %+v, library %+v", m.Conformal, want)
	}
	before, _ := m0.Sum()
	after, _ := m.Sum()
	for _, w := range []string{"in-sample check: no training rows found", "mode class", "benign", "bad",
		fmt.Sprintf("%.6g", 1-want.Thresholds[1].Q), "hash " + after + " (was " + before + ")"} {
		if !strings.Contains(out, w) {
			t.Errorf("calibrate: output lacks %q:\n%s", w, out)
		}
	}

	// coverage on the test rows matches the library's counts
	out, err = capture(t, func() error { return coverage([]string{"-model", model, "-in", test, "-target", "label"}) })
	if err != nil {
		t.Fatalf("coverage: %v\n%s", err, out)
	}
	tX, ty := rowsOf(t, m, test)
	r, err := m.Coverage(tX, ty)
	if err != nil {
		t.Fatal(err)
	}
	wants := []string{"promised at least 90%", fmt.Sprintf("%-20s %8d %8d", "all rows", r.Rows, r.Covered),
		fmt.Sprintf("sets: %d with one class, %d with two or more, %d empty", r.Single, r.Multi, r.Empty)}
	for _, pc := range r.PerClass {
		wants = append(wants, fmt.Sprintf("%-20s %8d %8d", className(m, pc.Class), pc.Rows, pc.Covered))
		if pc.Alone > 0 {
			wants = append(wants, fmt.Sprintf("%8d rows, %d truly %s", pc.Alone, pc.Right, className(m, pc.Class)))
		}
	}
	for _, w := range wants {
		if !strings.Contains(out, w) {
			t.Errorf("coverage: output lacks %q:\n%s", w, out)
		}
	}
	if strings.Contains(out, "calibration rows") {
		t.Errorf("coverage on test rows warns about calibration rows:\n%s", out)
	}
	if out, _ := capture(t, func() error { return coverage([]string{"-model", model, "-in", held, "-target", "label"}) }); !strings.Contains(out, "exactly the calibration rows") {
		t.Errorf("coverage on the calibration rows does not say so:\n%s", out)
	}

	// predict -set: every row's cell is the library's set
	out, err = capture(t, func() error { return predict([]string{"-model", model, "-in", test, "-set"}) })
	if err != nil {
		t.Fatal(err)
	}
	recs, err := csv.NewReader(strings.NewReader(out)).ReadAll()
	if err != nil || len(recs) != len(tX)+1 || recs[0][3] != "set" {
		t.Fatalf("predict -set: %v, %d records, header %v", err, len(recs), recs[0])
	}
	kinds := map[int]int{}
	for i, x := range tX {
		set, _ := m.PredictSet(x)
		kinds[len(set)]++
		if got := recs[i+1][3]; got != fmtSet(m, set) {
			t.Errorf("row %d: set %q, library %q", i+1, got, fmtSet(m, set))
		}
	}
	if kinds[1] == 0 || kinds[2] == 0 {
		t.Errorf("fixture: want one-class and two-class sets, got %v", kinds)
	}
	if !strings.Contains(out, ",{bad|benign}\n") || !strings.Contains(out, ",{benign}\n") {
		t.Errorf("predict -set: want cells written {bad|benign} and {benign}:\n%s", out[:min(len(out), 400)])
	}
	if fmtSet(m, nil) != "{}" {
		t.Errorf("empty set written %q, want {}", fmtSet(m, nil))
	}

	for _, c := range []struct {
		name string
		run  func() error
		want string
	}{
		{"why", func() error {
			return why([]string{"-model", model, "-in", filepath.Join(dir, "review.csv"), "-row", "1"})
		}, "set at 90%: {"},
		{"info", func() error { return info([]string{"-model", model}) }, "conformal: alpha 0.1 (sets hold the true class at least 90% of the time), mode class"},
	} {
		if out, err := capture(t, c.run); err != nil || !strings.Contains(out, c.want) {
			t.Errorf("%s: err %v, output lacks %q:\n%s", c.name, err, c.want, out)
		}
	}
}

func TestConformalCommandErrors(t *testing.T) {
	_, model, held, test := conformalFixture(t)
	// a refused predict -set prints nothing, not a header and then an error
	if out, err := capture(t, func() error { return predict([]string{"-model", model, "-in", test, "-set"}) }); err == nil || out != "" {
		t.Errorf("predict -set uncalibrated: err %v, output %q", err, out)
	}
	// regression models have no class labels to read from a CSV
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
	if _, err := capture(t, func() error { return calibrate([]string{"-model", rmodel, "-in", held, "-target", "label"}) }); err == nil || !strings.Contains(err.Error(), "regression") {
		t.Errorf("calibrate a regression model: err %v, want it to name regression", err)
	}
	rm.Conformal, _ = rm.Calibrate(X, y, 0.1, "")
	if err := rm.SaveFile(rmodel); err != nil {
		t.Fatal(err)
	}
	if _, err := capture(t, func() error { return coverage([]string{"-model", rmodel, "-in", test, "-target", "label"}) }); err == nil || !strings.Contains(err.Error(), "regression") {
		t.Errorf("coverage on a regression model: err %v, want it to name regression", err)
	}
	// predict on a regression model prints the value and, with -set, the interval
	out, err := capture(t, func() error { return predict([]string{"-model", rmodel, "-in", test, "-set"}) })
	if err != nil {
		t.Fatalf("predict -set on a regression model: %v", err)
	}
	recs, _ := csv.NewReader(strings.NewReader(out)).ReadAll()
	header, rows0, _, _ := readCSV(test)
	cols, _ := alignFeatures(header, rm.FeatureNames)
	x0, _ := features(header, rows0[0], cols)
	lo, hi, _ := rm.PredictInterval(x0)
	if want := []string{rows0[0][0], strconv.FormatFloat(rm.PredictValue(x0), 'g', -1, 64), "", "[" + fmtNum(lo) + ", " + fmtNum(hi) + "]"}; !slices.Equal(recs[1], want) {
		t.Errorf("regression predict row 1: %v, want %v", recs[1], want)
	}

	for _, c := range []struct {
		name string
		run  func() error
		want string
	}{
		{"coverage uncalibrated", func() error { return coverage([]string{"-model", model, "-in", test, "-target", "label"}) }, "not calibrated"},
		{"predict -set uncalibrated", func() error { return predict([]string{"-model", model, "-in", test, "-set"}) }, "not calibrated"},
		{"alpha 0", func() error {
			return calibrate([]string{"-model", model, "-in", held, "-target", "label", "-alpha", "0"})
		}, "not in (0,1)"},
		{"unknown mode", func() error {
			return calibrate([]string{"-model", model, "-in", held, "-target", "label", "-mode", "x"})
		}, "unknown conformal mode"},
		{"no target", func() error { return calibrate([]string{"-model", model, "-in", held}) }, "needs -in and -target"},
	} {
		if _, err := capture(t, c.run); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: err %v, want %q", c.name, err, c.want)
		}
	}
}

// short flags a class more than two standard errors below the promise, the
// errors from both the test rows and the calibration rows. At alpha 0.1 with
// 1000 of each: se = sqrt(0.09 * (1/1000 + 1/1002)) = 0.01341, so the line
// is at 0.9 - 0.02682 = 0.87318.
func TestShort(t *testing.T) {
	c := &grove.Conformal{Alpha: 0.1, Mode: grove.ConformalByClass, Rows: 5000,
		Thresholds: []grove.ConformalThreshold{{N: 4000}, {N: 1000}}}
	for _, tc := range []struct {
		covered int
		want    bool
	}{{870, true}, {873, true}, {874, false}, {880, false}, {950, false}} {
		if got := short(c, grove.ClassCoverage{Class: 1, Rows: 1000, Covered: tc.covered}); got != tc.want {
			t.Errorf("class 1, %d/1000 covered: short %v, want %v", tc.covered, got, tc.want)
		}
	}
	// class 0 has 4000 calibration rows, so its line is higher: 0.9 - 2*sqrt(0.09*(0.001+1/4002)) = 0.87879
	if !short(c, grove.ClassCoverage{Class: 0, Rows: 1000, Covered: 878}) || short(c, grove.ClassCoverage{Class: 0, Rows: 1000, Covered: 879}) {
		t.Error("class 0 should use its own 4000 calibration rows")
	}
	// marginal: the calibration rows are all 5000, so the line rises to
	// 0.9 - 2*sqrt(0.09*(0.001+1/5002)) = 0.87922, and 875 (fine for class 1
	// in class mode, above 0.87318) is short
	if short(c, grove.ClassCoverage{Class: 1, Rows: 1000, Covered: 875}) {
		t.Error("class mode, class 1: 875/1000 is above its line")
	}
	c.Mode = grove.ConformalMarginal
	if !short(c, grove.ClassCoverage{Class: 1, Rows: 1000, Covered: 875}) {
		t.Error("marginal should use all 5000 calibration rows")
	}
}
