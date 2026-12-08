package main

import (
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"

	"github.com/netstar-labs/grove"
)

// The commands in this file answer "why" for a reviewer or researcher: info
// (what the model is and what it was trained on), why (one row's verdict,
// whether the model can speak to it, what drove it and what would flip it),
// sweep (the exact output along one feature) and tune (the best cut on
// labelled data, with calibration and an in-sample check).

// ---- info ------------------------------------------------------------------

func info(args []string) error {
	fs := flagset("info")
	modelPath := fs.String("model", "model.json", "model path")
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	m, err := grove.LoadFile(*modelPath) // Load refuses a model whose stored hash does not match
	if err != nil {
		return err
	}
	sum, err := m.Sum()
	if err != nil {
		return err
	}
	if m.Hash != "" {
		fmt.Printf("hash:      %s (verified)\n", sum)
	} else {
		fmt.Printf("hash:      %s (computed; the file stores none)\n", sum)
	}
	fmt.Printf("objective: %s, %d features, %d trees", m.Objective, m.NumFeature, m.TreeCount())
	if len(m.Classes) > 0 {
		fmt.Printf(", classes %v", termSafeAll(m.Classes))
	}
	fmt.Println()
	if pv := m.Provenance; pv != nil {
		p := pv.Params
		grew := fmt.Sprintf("%d grew trees", pv.TrainRows)
		if pv.Weighted {
			grew += ", weighted"
		}
		if pv.ZeroWeightRows > 0 {
			grew += fmt.Sprintf("; %d weighed 0", pv.ZeroWeightRows)
		}
		fmt.Printf("trained:   %d rows (%s), data hash %s\n", pv.Rows, grew, termSafe(pv.DataHash))
		es := "off"
		if p.EarlyStop > 0 {
			es = fmt.Sprintf("%d rounds on a %g hold-out", p.EarlyStop, p.ValFraction)
			if pv.ValGroups > 0 {
				es += fmt.Sprintf(" of %d whole group%s", pv.ValGroups, map[bool]string{true: "s"}[pv.ValGroups > 1])
			}
		}
		fmt.Printf("params:    rounds %d, depth %d, lr %g, bins %d, lambda %g, subsample %g, early stop %s, seed %d\n",
			p.Rounds, p.MaxDepth, p.LearningRate, p.MaxBins, p.Lambda, p.Subsample, es, p.Seed)
	} else {
		fmt.Println("trained:   no provenance (saved by an older grove; retrain to record it)")
	}
	if m.Monotone != nil {
		var up, down []string
		for f, c := range m.Monotone {
			name := featName(m, f)
			switch c {
			case 1:
				up = append(up, name)
			case -1:
				down = append(down, name)
			}
		}
		fmt.Printf("monotone:  increasing %s; decreasing %s (checked on load)\n", listOrNone(up), listOrNone(down))
	}
	printCalibration(m)
	imp := m.Importance()
	fmt.Printf("%-28s %12s %12s %8s %8s %12s\n", "feature", "train min", "train max", "seen", "missing", "gain")
	omitted := 0 // features with no name and no gain: a model can declare millions
	for f := 0; f < m.NumFeature; f++ {
		if f >= len(m.FeatureNames) && imp[f] == 0 {
			omitted++
			continue
		}
		lo, hi, seen, miss := "-", "-", "-", "-"
		if f < len(m.Ranges) {
			r := m.Ranges[f]
			seen, miss = strconv.Itoa(r.Seen), strconv.Itoa(r.Missing)
			if r.Seen > 0 {
				lo, hi = fmtNum(r.Lo), fmtNum(r.Hi)
			}
		}
		fmt.Printf("%-28s %12s %12s %8s %8s %12.1f\n", truncStr(featName(m, f), 28), lo, hi, seen, miss, imp[f])
	}
	if omitted > 0 {
		fmt.Printf("(%d features with no name and zero gain not listed)\n", omitted)
	}
	return nil
}

// ---- why -------------------------------------------------------------------

func why(args []string) error {
	fs := flagset("why")
	modelPath := fs.String("model", "model.json", "model path")
	in := fs.String("in", "", "input CSV with header (required); an empty cell is a missing value")
	row := fs.Int("row", 0, "explain only this data row (1 = first row after the header)")
	source := fs.String("source", "", "explain only rows whose source column equals this")
	cut := fs.Float64("cut", 0, "binary decision cut on P(class 1) (default 0.5)")
	marginF := fs.String("margin", "", "binary decision cut as a log-odds margin, exact (overrides -cut; tune prints it)")
	top := fs.Int("top", 8, "how many contributions and flips to list")
	method := fs.String("method", "shap", "how to split the score: shap (Shapley values, a fair division) or saabas (path attribution, faster; favours features split near the roots)")
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if *method != "saabas" && *method != "shap" {
		return fmt.Errorf("-method %q: want shap or saabas", *method)
	}
	m, header, rows, cols, err := whyInput(*modelPath, *in)
	if err != nil {
		return err
	}
	sel, err := selectRows(header, rows, *row, *source)
	if err != nil {
		return err
	}
	margin, cutLabel, err := decisionCut(*cut, *marginF)
	if err != nil {
		return err
	}
	for k, ri := range sel {
		if k > 0 {
			fmt.Println()
		}
		x, err := featuresMissing(header, rows[ri], cols)
		if err != nil {
			return fmt.Errorf("row %d: %w", ri+1, err)
		}
		if err := whyRow(m, header, rows[ri], ri, x, cutLabel, margin, *top, *method); err != nil {
			return err
		}
	}
	return nil
}

func whyRow(m *grove.Model, header, r []string, ri int, x []float64, cutLabel string, margin float64, top int, method string) error {
	label := rowLabel(header, r, ri)
	ec, scale, headline := verdict(m, x, margin, cutLabel)
	fmt.Printf("%s: %s\n", label, headline)
	whySet(m, x)

	switch a, err := m.Assess(x); {
	case err != nil:
		fmt.Printf("status: not assessed (%s)\n", termSafe(err.Error()))
	case a.Status == grove.Determined:
		fmt.Println("status: determined (every feature this row's paths read is inside the training data)")
	default:
		fmt.Printf("status: %s; the model has no evidence for this row:\n", a.Status)
		for _, is := range a.Issues {
			if is.Feature < 0 {
				fmt.Printf("  %s\n", termSafe(is.Reason))
				continue
			}
			fmt.Printf("  %s = %s: %s\n", termSafe(is.Name), fmtNum(is.Value), termSafe(is.Reason))
		}
	}

	explain, how := m.Explain, ""
	if method == "shap" {
		explain, how = m.SHAP, "Shapley values, "
	}
	e, err := explain(x, ec)
	if err != nil {
		fmt.Printf("why: not available (%s)\n", termSafe(err.Error()))
	} else {
		fmt.Printf("why (%s%s: bias %s, total %s):\n", how, scale, fmtSigned(e.Bias), fmtSigned(e.Raw))
		for i, c := range e.Contribs {
			if i == top {
				fmt.Printf("  ... %d more\n", len(e.Contribs)-top)
				break
			}
			fmt.Printf("  %9s  %s = %s\n", fmtSigned(c.Delta), termSafe(c.Name), fmtNum(c.Value))
		}
	}

	if m.Objective == grove.Regression {
		return nil
	}
	fl, err := m.Flips(x, margin)
	if err != nil {
		return err
	}
	fmt.Println("nearest flips (one feature changed at a time; other features fixed):")
	n := 0
	for _, f := range fl {
		if n == top {
			break
		}
		var moves []string
		if f.Down != nil {
			moves = append(moves, fmt.Sprintf("down to %s -> %s (%.4f) for %s", fmtNum(f.Down.Hi), className(m, f.Down.To), f.Down.Score, span(f.Down.Lo, f.Down.Hi)))
		}
		if f.Up != nil {
			moves = append(moves, fmt.Sprintf("up past %s -> %s (%.4f) for %s", fmtNum(f.Up.Lo), className(m, f.Up.To), f.Up.Score, span(f.Up.Lo, f.Up.Hi)))
		}
		for _, mv := range f.Fills {
			moves = append(moves, fmt.Sprintf("filled in as %s -> %s", span(mv.Lo, mv.Hi), className(m, mv.To)))
		}
		if f.Missing >= 0 {
			moves = append(moves, "missing -> "+className(m, f.Missing))
		}
		if len(moves) == 0 {
			continue
		}
		dist := ""
		if !math.IsInf(f.Distance, 1) && len(m.Ranges) > 0 {
			dist = fmt.Sprintf("  [%.3g of range]", f.Distance)
		}
		fmt.Printf("  %-20s %s: %s%s\n", truncStr(f.Name, 20), fmtNum(f.Value), strings.Join(moves, "; "), dist)
		n++
	}
	if n == 0 {
		fmt.Println("  none: no single-feature change flips this row")
	}
	return nil
}

// rowLabel names a data row for output: "row 3", or "row 3 (fast)" when the
// input has a source column and the row's cell is not empty.
func rowLabel(header, r []string, ri int) string {
	label := fmt.Sprintf("row %d", ri+1)
	if sc := slices.Index(header, "source"); sc >= 0 && r[sc] != "" {
		label += " (" + termSafe(r[sc]) + ")"
	}
	return label
}

// verdict decides one row: the class index whose raw score Explain and SHAP
// split (ec), the scale of that score, and the headline why prints after the
// row's label. why and viz both call it, so they cannot describe a
// row differently.
func verdict(m *grove.Model, x []float64, margin float64, cutLabel string) (ec int, scale, headline string) {
	switch {
	case m.Objective == grove.Regression:
		return 0, "value", fmt.Sprintf("predicted value %s", fmtNum(m.PredictValue(x)))
	case m.NumClass == 1:
		c := 0
		if m.RawScore(x, 0) >= margin {
			c = 1
		}
		return 0, "log-odds of " + className(m, 1),
			fmt.Sprintf("predicted %s, P(%s) = %.4f, cut %s", className(m, c), className(m, 1), m.Predict(x)[0], cutLabel)
	}
	p := m.Predict(x)
	c := m.ClassOf(p)
	return c, "raw score of " + className(m, c), fmt.Sprintf("predicted %s, P = %.4f", className(m, c), p[c])
}

// whySet prints the row's conformal set (or interval) when the model is
// calibrated.
func whySet(m *grove.Model, x []float64) {
	c := m.Conformal
	if c == nil {
		return
	}
	level := pct(1 - c.Alpha)
	if m.Objective == grove.Regression {
		lo, hi, err := m.PredictInterval(x)
		if err == nil {
			fmt.Printf("interval at %s: [%s, %s]\n", level, fmtNum(lo), fmtNum(hi))
		}
		return
	}
	set, err := m.PredictSet(x)
	if err != nil {
		return
	}
	switch len(set) {
	case 0:
		fmt.Printf("set at %s: {}; no class is plausible at this level: the row is unlike the calibration rows\n", level)
	case 1:
		fmt.Printf("set at %s: %s\n", level, fmtSet(m, set))
	default:
		fmt.Printf("set at %s: %s; the model cannot tell these apart at this level\n", level, fmtSet(m, set))
	}
}

// ---- sweep -----------------------------------------------------------------

func sweep(args []string) error {
	fs := flagset("sweep")
	modelPath := fs.String("model", "model.json", "model path")
	in := fs.String("in", "", "input CSV with header (required); an empty cell is a missing value")
	row := fs.Int("row", 0, "data row to sweep from (1 = first row after the header)")
	source := fs.String("source", "", "sweep from the row whose source column equals this")
	feature := fs.String("feature", "", "feature to sweep (required)")
	cut := fs.Float64("cut", 0, "binary decision cut on P(class 1) (default 0.5)")
	marginF := fs.String("margin", "", "binary decision cut as a log-odds margin, exact (overrides -cut; tune prints it)")
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if *feature == "" {
		return fmt.Errorf("sweep needs -feature")
	}
	m, header, rows, cols, err := whyInput(*modelPath, *in)
	if err != nil {
		return err
	}
	sel, err := selectRows(header, rows, *row, *source)
	if err != nil {
		return err
	}
	if len(sel) != 1 {
		return fmt.Errorf("sweep needs exactly one row: give -row or a unique -source (%d rows selected)", len(sel))
	}
	f := slices.Index(m.FeatureNames, *feature)
	if f < 0 {
		return fmt.Errorf("model has no feature %q", *feature)
	}
	x, err := featuresMissing(header, rows[sel[0]], cols)
	if err != nil {
		return err
	}
	margin, cutLabel, err := decisionCut(*cut, *marginF)
	if err != nil {
		return err
	}
	s, err := m.Sweep(x, f, margin)
	if err != nil {
		return err
	}
	scoreName := "score"
	switch {
	case m.Objective == grove.Regression:
		scoreName = "value"
	case m.NumClass == 1:
		scoreName = "P(" + className(m, 1) + ")"
	}
	fmt.Printf("%s for row %d (value %s), other features fixed", termSafe(s.Name), sel[0]+1, fmtNum(s.Value))
	if m.NumClass == 1 && m.Objective != grove.Regression {
		fmt.Printf(", cut %s", cutLabel)
	}
	fmt.Println()
	if len(m.Ranges) > f && m.Ranges[f].Seen > 0 {
		fmt.Printf("training range [%s, %s]\n", fmtNum(m.Ranges[f].Lo), fmtNum(m.Ranges[f].Hi))
	}
	fmt.Printf("  %-34s %-16s %10s\n", "values", "class", scoreName)
	prev := -1
	for i, r := range s.Regimes {
		values := "missing"
		if !r.Missing {
			values = span(r.Lo, r.Hi)
		}
		cls := className(m, r.Class)
		if m.Objective == grove.Regression {
			cls = "-"
		}
		mark := ""
		if i == s.Current {
			mark += "  <- this row"
		}
		if !r.Missing && prev >= 0 && r.Class != prev && m.Objective != grove.Regression {
			mark += "  * class changes"
		}
		if !r.Missing {
			prev = r.Class
		}
		fmt.Printf("  %-34s %-16s %10.4f%s\n", values, truncStr(cls, 16), r.Score, mark)
	}
	return nil
}

// ---- tune ------------------------------------------------------------------

func tune(args []string) error {
	fs := flagset("tune")
	modelPath := fs.String("model", "model.json", "binary model path")
	in := fs.String("in", "", "labelled CSV with header (required); use rows the model was not trained on")
	target := fs.String("target", "", "label column (required)")
	metric := fs.String("metric", "f1", "what to maximize: f1, youden, accuracy, cost or precision")
	fpCost := fs.Float64("fp-cost", 1, "cost of a false positive (metric cost)")
	fnCost := fs.Float64("fn-cost", 1, "cost of a false negative (metric cost)")
	minPrec := fs.Float64("min-precision", 0.95, "precision floor; maximizes recall above it (metric precision)")
	bins := fs.Int("bins", 10, "calibration bands")
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if *in == "" || *target == "" {
		return fmt.Errorf("tune needs -in and -target")
	}
	m, header, rows, lines, cols, err := loadModelAndRows(*modelPath, *in)
	if err != nil {
		return err
	}
	if m.Objective != grove.Binary {
		return fmt.Errorf("tune needs a binary model, this one is %s", m.Objective)
	}
	X, y, err := labelled(m, header, rows, lines, cols, *target)
	if err != nil {
		return err
	}
	printOverlap(m, X, y)

	raw := make([]float64, len(X))
	prob := make([]float64, len(X))
	yi := make([]int, len(X))
	for i, x := range X {
		raw[i] = m.RawScore(x, 0)
		prob[i] = m.Predict(x)[0]
		yi[i] = int(y[i])
	}
	mt := grove.Metric{Kind: *metric, FPCost: *fpCost, FNCost: *fnCost, MinPrecision: *minPrec}
	res, err := grove.TuneCut(raw, yi, mt)
	if err != nil {
		return err
	}
	lo, hi := "0", "1"
	if !math.IsInf(res.MarginLo, -1) {
		lo = fmt.Sprintf("%.6g", sigmoidF(res.MarginLo))
	}
	if !math.IsInf(res.MarginHi, 1) {
		hi = fmt.Sprintf("%.6g", sigmoidF(res.MarginHi))
	}
	pos := className(m, 1)
	fmt.Printf("best cut for %s: predict %s when P(%s) >= %.6g (log-odds %.6g)\n", *metric, pos, pos, res.Cut, res.Margin)
	fmt.Printf("  every cut in (%s, %s] gives the same counts; %d other interval(s) tie\n", lo, hi, res.Ties)
	if mg, err := grove.Margin(res.Cut); err != nil || !(mg > res.MarginLo && mg <= res.MarginHi) {
		fmt.Printf("  note: the probability rounds outside that interval; pass -margin %.17g to why and sweep instead of -cut\n", res.Margin)
	}
	printConfusion("at the best cut", res.Confusion)
	printConfusion("at 0.5, for comparison", grove.ConfusionAt(raw, yi, 0))

	cal, brier, err := grove.Calibration(prob, yi, *bins)
	if err != nil {
		return err
	}
	fmt.Printf("calibration (Brier %.4f; lower is better):\n", brier)
	fmt.Printf("  %-13s %7s %10s %10s\n", "P band", "rows", "mean P", "observed")
	for _, b := range cal {
		if b.N == 0 {
			continue
		}
		fmt.Printf("  [%.2f, %.2f%s %7d %10.4f %10.4f\n", b.Lo, b.Hi, closeBracket(b.Hi), b.N, b.MeanPred, b.Observed)
	}
	return nil
}

func closeBracket(hi float64) string {
	if hi >= 1 {
		return "]"
	}
	return ")"
}

func printConfusion(title string, c grove.Confusion) {
	fmt.Printf("  %-24s TP %d  FP %d  TN %d  FN %d   precision %.4f  recall %.4f  F1 %.4f  FPR %.4f\n",
		title, c.TP, c.FP, c.TN, c.FN, c.Precision(), c.Recall(), c.F1(), c.FPR())
}

// printOverlap says whether the labelled rows are training rows.
func printOverlap(m *grove.Model, X [][]float64, y []float64) {
	o, err := m.Overlap(X, y)
	switch {
	case err != nil:
		fmt.Printf("in-sample check: not available (%s)\n", termSafe(err.Error()))
	case o.SameData:
		fmt.Println("WARNING: these are exactly the training rows; every number below is in-sample and optimistic")
	case o.Found > 0:
		how := "estimated from"
		if o.Exact {
			how = "checked on"
		}
		fmt.Printf("WARNING: about %.0f%% of these rows are training rows (%s %d of %d rows); numbers are partly in-sample\n",
			100*o.Fraction(), how, o.Sampled, o.Rows)
	default:
		how := fmt.Sprintf("of %d sampled rows", o.Sampled)
		if o.Exact {
			how = "all rows checked"
		}
		fmt.Printf("in-sample check: no training rows found (%s)\n", how)
	}
}

// labelled reads the feature matrix and class-index labels, as Fit saw them.
func labelled(m *grove.Model, header []string, rows [][]string, lines []int, cols []int, target string) ([][]float64, []float64, error) {
	tCol := slices.Index(header, target)
	if tCol < 0 {
		return nil, nil, fmt.Errorf("target column %q not found", target)
	}
	if len(m.Classes) == 0 {
		return nil, nil, fmt.Errorf("model stores no class names, so labels cannot be matched")
	}
	if err := trimLabels(rows, lines, tCol, target); err != nil {
		return nil, nil, err
	}
	X := make([][]float64, len(rows))
	y := make([]float64, len(rows))
	for i, r := range rows {
		x, err := features(header, r, cols)
		if err != nil {
			return nil, nil, fmt.Errorf("line %d: %w", lines[i], err)
		}
		c := slices.Index(m.Classes, r[tCol])
		if c < 0 {
			return nil, nil, fmt.Errorf("line %d: label %q is not one of the model's classes %v", lines[i], r[tCol], m.Classes)
		}
		X[i], y[i] = x, float64(c)
	}
	return X, y, nil
}

// ---- shared ----------------------------------------------------------------

// whyInput loads the model and the rows for why and sweep.
func whyInput(modelPath, in string) (*grove.Model, []string, [][]string, []int, error) {
	if in == "" {
		return nil, nil, nil, nil, fmt.Errorf("needs -in")
	}
	m, header, rows, _, cols, err := loadModelAndRows(modelPath, in)
	return m, header, rows, cols, err
}

// selectRows picks data rows by 1-based number or by source value; neither
// selects every row.
func selectRows(header []string, rows [][]string, row int, source string) ([]int, error) {
	switch {
	case row != 0 && source != "":
		return nil, fmt.Errorf("give -row or -source, not both")
	case row != 0:
		if row < 1 || row > len(rows) {
			return nil, fmt.Errorf("-row %d out of range: %d data rows", row, len(rows))
		}
		return []int{row - 1}, nil
	case source != "":
		sc := slices.Index(header, "source")
		if sc < 0 {
			return nil, fmt.Errorf("-source given but the input has no source column")
		}
		var out []int
		for i, r := range rows {
			if r[sc] == source {
				out = append(out, i)
			}
		}
		if len(out) == 0 {
			return nil, fmt.Errorf("no row has source %q", source)
		}
		return out, nil
	}
	out := make([]int, len(rows))
	for i := range out {
		out[i] = i
	}
	return out, nil
}

// featuresMissing is features, except that an empty cell is a missing value
// (NaN), so a reviewer can ask what the model does without a feature.
func featuresMissing(header, row []string, cols []int) ([]float64, error) {
	x := make([]float64, len(cols))
	for j, c := range cols {
		if strings.TrimSpace(row[c]) == "" {
			x[j] = math.NaN()
			continue
		}
		v, err := features(header, row, cols[j:j+1])
		if err != nil {
			return nil, err
		}
		x[j] = v[0]
	}
	return x, nil
}

// featName names feature f for output, safe to print.
func featName(m *grove.Model, f int) string {
	if f < len(m.FeatureNames) {
		return termSafe(m.FeatureNames[f])
	}
	return fmt.Sprintf("f%d", f)
}

// decisionCut turns the -cut and -margin flags into the raw-score margin the
// library compares against, and a label for the output.
func decisionCut(cut float64, margin string) (float64, string, error) {
	if margin != "" {
		v, err := strconv.ParseFloat(margin, 64)
		if err != nil || math.IsNaN(v) {
			return 0, "", fmt.Errorf("-margin %q is not a number", margin)
		}
		return v, "at log-odds " + margin, nil
	}
	mg, err := grove.Margin(cut)
	if err != nil {
		return 0, "", err
	}
	if cut == 0 {
		return mg, "0.5", nil
	}
	return mg, strconv.FormatFloat(cut, 'g', -1, 64), nil
}

// span prints the interval (lo, hi] with open infinite ends.
func span(lo, hi float64) string {
	l, h := "-inf", fmtNum(hi)+"]"
	if !math.IsInf(lo, -1) {
		l = fmtNum(lo)
	}
	if math.IsInf(hi, 1) {
		h = "+inf)"
	}
	return "(" + l + ", " + h
}

func fmtNum(v float64) string {
	if v != v {
		return "missing"
	}
	return strconv.FormatFloat(v, 'g', 6, 64)
}

func fmtSigned(v float64) string { return fmt.Sprintf("%+.4f", v) }

func sigmoidF(x float64) float64 { return 1 / (1 + math.Exp(-x)) }

// listOrNone joins names with commas, or says none.
func listOrNone(names []string) string {
	if len(names) == 0 {
		return "none"
	}
	return strings.Join(names, ",")
}
