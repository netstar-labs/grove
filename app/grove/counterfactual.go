package main

import (
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"

	"github.com/netstar-labs/grove"
)

// counterfactual answers "what is the smallest change that gets this row a
// different verdict?" over up to two features at once, inside the training
// range and the rules given. docs/why.md explains how it is exact.

func counterfactual(args []string) error {
	fs := flagset("counterfactual")
	modelPath := fs.String("model", "model.json", "model path")
	in := fs.String("in", "", "input CSV with header (required); an empty cell is a missing value")
	row := fs.Int("row", 0, "only this data row (1 = first row after the header)")
	source := fs.String("source", "", "only rows whose source column equals this")
	cut := fs.Float64("cut", 0, "binary decision cut on P(class 1) (default 0.5)")
	marginF := fs.String("margin", "", "binary decision cut as a log-odds margin, exact (overrides -cut)")
	target := fs.String("target", "", "class to reach (default: any other class)")
	n := fs.Int("n", 5, "how many answers, cheapest first, each over different features")
	maxF := fs.Int("features", 2, "how many features may change together: 1 or 2")
	fixed := fs.String("fixed", "", "comma list of features that must not change")
	up := fs.String("up", "", "comma list of features that may only increase")
	down := fs.String("down", "", "comma list of features that may only decrease")
	minF := fs.String("min", "", "lowest allowed values, name=value,...")
	maxV := fs.String("max", "", "highest allowed values, name=value,...")
	weight := fs.String("weight", "", "cost weights, name=w,... (default 1; larger is harder to change)")
	anyStatus := fs.Bool("any-status", false, "also accept changed rows the model has no evidence for (not determined)")
	maxEval := fs.Int("max-eval", 0, "work budget per row, in changed rows scored (default 100000000)")
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	m, header, rows, cols, err := whyInput(*modelPath, *in)
	if err != nil {
		return err
	}
	if m.Objective == grove.Regression {
		return fmt.Errorf("counterfactual needs a classifier; this model is regression")
	}
	sel, err := selectRows(header, rows, *row, *source)
	if err != nil {
		return err
	}
	margin, cutLabel, err := decisionCut(*cut, *marginF)
	if err != nil {
		return err
	}
	if *maxF != 1 && *maxF != 2 {
		return fmt.Errorf("-features %d: want 1 or 2", *maxF)
	}
	o := grove.CounterfactualOptions{Margin: margin, N: *n, MaxFeatures: *maxF, AllowUndetermined: *anyStatus, MaxEval: *maxEval}
	if o.Rules, err = rules(m, *fixed, *up, *down, *minF, *maxV, *weight); err != nil {
		return err
	}
	if *target != "" {
		t := slices.Index(m.Classes, *target)
		if t < 0 {
			if t, err = strconv.Atoi(*target); err != nil || len(m.Classes) > 0 {
				return fmt.Errorf("-target %q is not one of the model's classes %v", *target, m.Classes)
			}
		}
		o.Target = &t
	}
	for k, ri := range sel {
		if k > 0 {
			fmt.Println()
		}
		x, err := featuresMissing(header, rows[ri], cols)
		if err != nil {
			return fmt.Errorf("row %d: %w", ri+1, err)
		}
		res, err := m.Counterfactuals(x, o)
		if err != nil {
			if len(sel) > 1 && o.Target != nil && alreadyClass(m, x, o) {
				fmt.Printf("%s: already %s\n", rowLabel(header, rows[ri], ri), className(m, *o.Target))
				continue
			}
			return fmt.Errorf("row %d: %w", ri+1, err)
		}
		printCounterfactuals(m, header, rows[ri], ri, x, res, o, cutLabel)
	}
	return nil
}

// rowLabel names a row as "row N", with its source in brackets when it has one.
func rowLabel(header, r []string, ri int) string {
	label := fmt.Sprintf("row %d", ri+1)
	if sc := slices.Index(header, "source"); sc >= 0 && r[sc] != "" {
		label += " (" + r[sc] + ")"
	}
	return label
}

// alreadyClass says whether the row is already decided as o.Target, the one
// reason a valid target is refused. A search of a single changed row reads the
// decided class without the cost of a full search.
func alreadyClass(m *grove.Model, x []float64, o grove.CounterfactualOptions) bool {
	res, err := m.Counterfactuals(x, grove.CounterfactualOptions{Margin: o.Margin, MaxEval: 1})
	return err == nil && res.Class == *o.Target
}

func printCounterfactuals(m *grove.Model, header, r []string, ri int, x []float64, res *grove.CounterfactualResult, o grove.CounterfactualOptions, cutLabel string) {
	label := rowLabel(header, r, ri)
	scoreOf := func(cls int, score float64) string {
		if m.NumClass == 1 {
			return fmt.Sprintf("P(%s) = %.4f", className(m, 1), score)
		}
		return fmt.Sprintf("P = %.4f", score)
	}
	p := m.Predict(x)
	cur := res.Class
	sc := p[0]
	if m.NumClass > 1 {
		sc = p[cur]
	}
	status := "not assessed"
	if a, err := m.Assess(x); err == nil {
		status = a.Status.String()
	}
	fmt.Printf("%s: predicted %s, %s", label, className(m, cur), scoreOf(cur, sc))
	if m.NumClass == 1 {
		fmt.Printf(", cut %s", cutLabel)
	}
	fmt.Printf("; status %s\n", status)
	goal := "any other class"
	if o.Target != nil {
		goal = className(m, *o.Target)
	}
	if len(res.Found) == 0 {
		fmt.Printf("no change to at most %d feature(s) reaches %s inside the training range and the rules", o.MaxFeatures, goal)
		if !o.AllowUndetermined {
			fmt.Print(" (with evidence; -any-status relaxes that)")
		}
		fmt.Println()
	} else {
		fmt.Printf("cheapest changes to reach %s (inside the training range; cost is each change as a share of its feature's range, times its weight):\n", goal)
		for i, cf := range res.Found {
			var parts []string
			for _, ch := range cf.Changes {
				to := fmtNum(ch.To)
				if ch.To == math.Nextafter(ch.Lo, math.Inf(1)) { // the trees send Lo itself the other way
					to = "just above " + fmtNum(ch.Lo)
				}
				parts = append(parts, fmt.Sprintf("%s %s -> %s (any of %s)", ch.Name, fmtNum(ch.From), to, span(ch.Lo, ch.Hi)))
			}
			st := ""
			if cf.Status != grove.Determined {
				st = "; status " + cf.Status.String()
			}
			fmt.Printf("  %d. cost %.4g: %s -> %s, %s%s\n", i+1, cf.Cost, strings.Join(parts, " and "), className(m, cf.Class), scoreOf(cf.Class, cf.Score), st)
		}
	}
	if res.Complete {
		fmt.Printf("search complete: %d changed rows scored\n", res.Evaluated)
	} else {
		fmt.Printf("search stopped after %d changed rows scored; cheaper changes may exist\n", res.Evaluated)
	}
}

// rules builds the per-feature rules from the flags, by feature name. A
// feature in more than one of -fixed, -up and -down is an error: whichever
// won, the other flag would be silently ignored.
func rules(m *grove.Model, fixed, up, down, minV, maxV, weight string) (map[int]grove.FeatureRule, error) {
	out := map[int]grove.FeatureRule{}
	seen := map[string]string{}
	index := func(name string) (int, error) {
		f := slices.Index(m.FeatureNames, name)
		if f < 0 {
			return 0, fmt.Errorf("model has no feature %q", name)
		}
		return f, nil
	}
	for _, l := range []struct {
		flag, list string
		set        func(*grove.FeatureRule)
	}{
		{"-fixed", fixed, func(r *grove.FeatureRule) { r.Fixed = true }},
		{"-up", up, func(r *grove.FeatureRule) { r.Dir = 1 }},
		{"-down", down, func(r *grove.FeatureRule) { r.Dir = -1 }},
	} {
		for name := range splitSet(l.list) {
			if prev, ok := seen[name]; ok {
				return nil, fmt.Errorf("%s in both %s and %s", name, prev, l.flag)
			}
			seen[name] = l.flag
			f, err := index(name)
			if err != nil {
				return nil, err
			}
			r := out[f]
			l.set(&r)
			out[f] = r
		}
	}
	for _, l := range []struct {
		flag, list string
		set        func(*grove.FeatureRule, float64)
	}{
		{"-min", minV, func(r *grove.FeatureRule, v float64) { r.Min = &v }},
		{"-max", maxV, func(r *grove.FeatureRule, v float64) { r.Max = &v }},
		{"-weight", weight, func(r *grove.FeatureRule, v float64) { r.Weight = v }},
	} {
		for kv := range splitSet(l.list) {
			name, val, ok := strings.Cut(kv, "=")
			v, err := strconv.ParseFloat(val, 64)
			if !ok || err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
				return nil, fmt.Errorf("%s %q: want name=number", l.flag, kv)
			}
			f, err := index(strings.TrimSpace(name))
			if err != nil {
				return nil, err
			}
			r := out[f]
			l.set(&r, v)
			out[f] = r
		}
	}
	return out, nil
}
