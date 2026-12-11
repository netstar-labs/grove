package main

import (
	"fmt"
	"math"
	"strings"

	"github.com/netstar-labs/grove"
)

// calibrate and coverage are conformal prediction for the CLI: calibrate
// stores a calibration in the model so predict -set and why can give each row
// a set of classes that holds the true class at a promised rate; coverage
// checks that promise on rows used for neither training nor calibration.
// docs/why.md explains the guarantee and why the default mode is per class.

// ---- calibrate -------------------------------------------------------------

func calibrate(args []string) error {
	fs := flagset("calibrate")
	modelPath := fs.String("model", "model.json", "model path")
	in := fs.String("in", "", "labelled CSV with header (required); rows the model was not trained on, kept apart from any test rows; an empty cell is a missing value")
	target := fs.String("target", "", "label column (required)")
	alpha := fs.Float64("alpha", 0.1, "miscoverage: a set misses the true class at most this often (0.1 = 90% coverage)")
	mode := fs.String("mode", grove.ConformalByClass, "class: coverage holds for every class; marginal: only on average over all rows")
	out := fs.String("out", "", "calibrated model path (default: overwrite -model)")
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if *in == "" || *target == "" {
		return fmt.Errorf("calibrate needs -in and -target")
	}
	// -out may be -model: writing over it is the default.
	if err := notInput("-out", *out, "-in", *in); err != nil {
		return err
	}
	m, header, rows, lines, cols, err := loadModelAndRows(*modelPath, *in)
	if err != nil {
		return err
	}
	if m.Objective == grove.Regression {
		return fmt.Errorf("calibrate reads class labels; calibrate a regression model through the library or the connectors")
	}
	X, y, err := labelled(m, header, rows, lines, cols, *target)
	if err != nil {
		return err
	}
	printOverlap(m, X, y)
	before, err := m.Sum()
	if err != nil {
		return err
	}
	c, err := m.Calibrate(X, y, *alpha, *mode)
	if err != nil {
		return err
	}
	m.Conformal = c
	after, err := m.Sum()
	if err != nil {
		return err
	}
	printCalibration(m)
	if *out == "" {
		*out = *modelPath
	}
	if err := m.SaveFile(*out); err != nil {
		return err
	}
	fmt.Printf("wrote %s: hash %s (was %s); the scores are unchanged, so a cut tuned before still holds, but re-pin the hash\n", *out, after, before)
	return nil
}

// printCalibration describes a model's calibration, one line per threshold.
func printCalibration(m *grove.Model) {
	c := m.Conformal
	if c == nil {
		fmt.Println("conformal: not calibrated (grove calibrate adds prediction sets)")
		return
	}
	fmt.Printf("conformal: alpha %g (%s at least %s of the time), mode %s, %d calibration rows, data hash %s\n",
		c.Alpha, holdsWhat(m), pct(1-c.Alpha), c.Mode, c.Rows, termSafe(c.DataHash))
	if m.Objective == grove.Regression {
		t := c.Thresholds[0]
		if t.All {
			fmt.Printf("  interval: unbounded; %d rows is too few for alpha %g (need %d)\n", t.N, c.Alpha, grove.ConformalMinRows(c.Alpha))
		} else {
			fmt.Printf("  interval: prediction +- %s\n", fmtNum(t.Q))
		}
		return
	}
	fmt.Printf("  %-20s %8s  %s\n", "class", "rows", "in the set when P(class) is at least")
	for i, t := range c.Thresholds {
		name := "every class"
		if c.Mode == grove.ConformalByClass {
			name = className(m, i)
		}
		rule := fmt.Sprintf("%.6g", 1-t.Q)
		if t.All {
			rule = fmt.Sprintf("always: %d rows is too few for alpha %g (need %d)", t.N, c.Alpha, grove.ConformalMinRows(c.Alpha))
		}
		fmt.Printf("  %-20s %8d  %s\n", truncStr(name, 20), t.N, rule)
	}
	if c.Mode == grove.ConformalMarginal && m.Objective != grove.Regression {
		fmt.Println("  marginal: a rare class can be covered far less often than promised; -mode class covers each class")
	}
}

func holdsWhat(m *grove.Model) string {
	if m.Objective == grove.Regression {
		return "intervals hold the true value"
	}
	return "sets hold the true class"
}

// fmtSet writes a prediction set as {a|b}; {} is the empty set.
func fmtSet(m *grove.Model, set []int) string {
	names := make([]string, len(set))
	for i, k := range set {
		names[i] = className(m, k)
	}
	return "{" + strings.Join(names, "|") + "}"
}

func pct(f float64) string { return fmt.Sprintf("%.4g%%", 100*f) }

// ---- coverage --------------------------------------------------------------

func coverage(args []string) error {
	fs := flagset("coverage")
	modelPath := fs.String("model", "model.json", "calibrated model path")
	in := fs.String("in", "", "labelled CSV with header (required); rows used for neither training nor calibration; an empty cell is a missing value")
	target := fs.String("target", "", "label column (required)")
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if *in == "" || *target == "" {
		return fmt.Errorf("coverage needs -in and -target")
	}
	m, header, rows, lines, cols, err := loadModelAndRows(*modelPath, *in)
	if err != nil {
		return err
	}
	c := m.Conformal
	if c == nil {
		return grove.ErrNoConformal
	}
	if m.Objective == grove.Regression {
		return fmt.Errorf("coverage reads class labels; check a regression model through the library or the connectors")
	}
	X, y, err := labelled(m, header, rows, lines, cols, *target)
	if err != nil {
		return err
	}
	printOverlap(m, X, y)
	if grove.DataHash(X, y) == c.DataHash {
		fmt.Println("WARNING: these are exactly the calibration rows; coverage on them is not a test")
	}
	r, err := m.Coverage(X, y)
	if err != nil {
		return err
	}
	fmt.Printf("coverage, promised at least %s (alpha %g, mode %s):\n", pct(1-c.Alpha), c.Alpha, c.Mode)
	fmt.Printf("  %-20s %8s %8s %9s\n", "true class", "rows", "covered", "coverage")
	fmt.Printf("  %-20s %8d %8d %9s\n", "all rows", r.Rows, r.Covered, pct(ratio(r.Covered, r.Rows)))
	for _, pc := range r.PerClass {
		if pc.Rows == 0 {
			continue
		}
		mark := ""
		if short(c, pc) {
			mark = "  < below the promise by more than sampling explains"
			if c.Mode == grove.ConformalMarginal {
				mark = "  < marginal mode does not promise per-class coverage; use -mode class"
			}
		}
		fmt.Printf("  %-20s %8d %8d %9s%s\n", truncStr(className(m, pc.Class), 20), pc.Rows, pc.Covered, pct(ratio(pc.Covered, pc.Rows)), mark)
	}
	fmt.Printf("sets: %d with one class, %d with two or more, %d empty; mean size %.3f\n", r.Single, r.Multi, r.Empty, r.MeanSize)
	for _, pc := range r.PerClass {
		if pc.Alone == 0 {
			continue
		}
		fmt.Printf("  %-20s %8d rows, %d truly %s (%s)\n", truncStr(fmtSet(m, []int{pc.Class})+" alone", 20), pc.Alone, pc.Right, className(m, pc.Class), pct(ratio(pc.Right, pc.Alone)))
	}
	fmt.Println("  coverage is a promise about the true class being in the set, not that a one-class set is right")
	return nil
}

// short reports a class covered less than the promise by more than two
// standard errors. Coverage on a finite test set varies with both the test
// rows and the calibration rows behind the threshold, so both count.
func short(c *grove.Conformal, pc grove.ClassCoverage) bool {
	nCal := c.Rows
	if c.Mode == grove.ConformalByClass && pc.Class < len(c.Thresholds) {
		nCal = c.Thresholds[pc.Class].N
	}
	a := c.Alpha
	se := math.Sqrt(a * (1 - a) * (1/float64(pc.Rows) + 1/float64(nCal+2)))
	return ratio(pc.Covered, pc.Rows) < 1-a-2*se
}
