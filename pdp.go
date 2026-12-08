package grove

import (
	"errors"
	"fmt"
	"math"
	"slices"
)

// PDRegime is a stretch of one feature's values, (Lo, Hi], over which the
// model's average output across a set of rows does not change.
type PDRegime struct {
	Lo, Hi  float64
	Missing bool      // the regime for the feature missing; Lo and Hi are NaN
	Mean    []float64 // the mean of Predict's output with the feature set to a value in the regime
}

// PartialDependence is the average output of the model as one feature takes
// every value, with every other feature left at each row's own values.
type PartialDependence struct {
	Feature int
	Name    string
	Rows    int        // how many rows were averaged
	Regimes []PDRegime // ascending; the missing regime, if any, is last
}

// PartialDependence averages the model's output over the rows X while feature f
// is set, on every row at once, to each value in turn. The output layout is
// Predict's: P(class 1) for Binary, one probability per class for Multiclass,
// the value for Regression. It returns an error for a tree deeper than 100,000
// levels (only a crafted file has one).
//
// It is exact for the rows given, not sampled along the feature: a tree
// compares f only with its split thresholds (the same ones Sweep uses), so
// between two adjacent thresholds every row routes the same way and the average
// cannot change. A regime for f missing comes last when any tree splits on f.
//
// Each row is walked once per tree, carrying the stretch of f's values that
// reaches each node, so a leaf's value is added to every regime it covers in
// one step: the cost is rows times trees, not rows times regimes times trees.
// The leaf values are summed in a different order from Predict's, so the
// means agree with Predict to float rounding (about 1e-13), not to the last
// bit; adjacent regimes whose means differ by at most 1e-12 times (1 + the
// mean's size) are merged, so at an output scale near 1e9, steps under about
// 1e-3 are merged.
//
// A partial dependence describes the model on these rows, not the world:
// setting f to a value pairs it with every row's other features, including
// combinations the data never has when features are correlated. Where no row
// has values of f near a regime, the mean there is an extrapolation.
func (m *Model) PartialDependence(X [][]float64, f int) (*PartialDependence, error) {
	if len(X) == 0 {
		return nil, errors.New("grove: partial dependence needs at least one row")
	}
	if f < 0 || f >= m.NumFeature {
		return nil, fmt.Errorf("grove: feature %d out of range [0,%d)", f, m.NumFeature)
	}
	for i, x := range X {
		if len(x) < m.NumFeature {
			return nil, fmt.Errorf("grove: row %d has %d features, model needs %d", i+1, len(x), m.NumFeature)
		}
	}
	if err := m.checkDepth(-1); err != nil {
		return nil, err
	}
	ts := m.thresholds(f)
	nreg := len(ts) + 1 // regime i holds (ts[i-1], ts[i]]; the last is above every threshold
	hasMiss := len(ts) > 0
	ncol := nreg
	if hasMiss {
		ncol++ // column nreg is the regime for f missing
	}
	nc := m.NumClass
	diff := make([][]float64, nc) // per class: the raw score of regime i, as differences
	for c := range diff {
		diff[c] = make([]float64, nreg+1)
	}
	missRaw := make([]float64, nc)
	var x []float64
	var walk func(t *tree, c, i, lo, hi int, miss bool)
	walk = func(t *tree, c, i, lo, hi int, miss bool) {
		if lo >= hi && !miss {
			return // no value of f reaches this node
		}
		n := &t.Nodes[i]
		switch {
		case n.Leaf:
			if lo < hi {
				diff[c][lo] += n.Value
				diff[c][hi] -= n.Value
			}
			if miss {
				missRaw[c] += n.Value
			}
		case n.Feature != f:
			goLeft := n.DefaultLeft
			if v := x[n.Feature]; v == v {
				goLeft = v <= n.Threshold
			}
			if goLeft {
				walk(t, c, n.Left, lo, hi, miss)
			} else {
				walk(t, c, n.Right, lo, hi, miss)
			}
		default:
			j, _ := slices.BinarySearch(ts, n.Threshold) // a value is left of the node iff its regime is <= j
			walk(t, c, n.Left, lo, min(hi, j+1), miss && n.DefaultLeft)
			walk(t, c, n.Right, max(lo, j+1), hi, miss && !n.DefaultLeft)
		}
	}
	out := func(raw []float64, into []float64) {
		switch {
		case m.Objective == Regression:
			into[0] += raw[0]
		case nc == 1:
			into[0] += sigmoid(raw[0])
		default:
			p := make([]float64, nc)
			softmax(raw, p)
			for k, v := range p {
				into[k] += v
			}
		}
	}
	width := nc
	if m.Objective == Regression || nc == 1 {
		width = 1
	}
	sum := make([][]float64, ncol) // per column: the running sum of outputs over rows
	for r := range sum {
		sum[r] = make([]float64, width)
	}
	for _, x = range X {
		for c := 0; c < nc; c++ {
			clear(diff[c])
			diff[c][0], diff[c][nreg] = m.Base[c], -m.Base[c]
			missRaw[c] = m.Base[c]
		}
		for _, round := range m.Rounds {
			for c := range round {
				walk(&round[c], c, 0, 0, nreg, hasMiss)
			}
		}
		run := make([]float64, nc)
		for r := 0; r < nreg; r++ {
			for c := 0; c < nc; c++ {
				run[c] += diff[c][r]
			}
			out(run, sum[r])
		}
		if hasMiss {
			out(missRaw, sum[nreg])
		}
	}
	for r := range sum {
		for k := range sum[r] {
			sum[r][k] /= float64(len(X))
		}
	}
	res := &PartialDependence{Feature: f, Name: m.featureName(f), Rows: len(X)}
	lo := math.Inf(-1)
	for r := 0; r < nreg; r++ {
		hi := math.Inf(1)
		if r < len(ts) {
			hi = ts[r]
		}
		if k := len(res.Regimes); k > 0 && sameMeans(res.Regimes[k-1].Mean, sum[r]) {
			res.Regimes[k-1].Hi = hi
		} else {
			res.Regimes = append(res.Regimes, PDRegime{Lo: lo, Hi: hi, Mean: sum[r]})
		}
		lo = hi
	}
	if hasMiss {
		res.Regimes = append(res.Regimes, PDRegime{Lo: math.NaN(), Hi: math.NaN(), Missing: true, Mean: sum[nreg]})
	}
	return res, nil
}

// sameMeans reports whether two regimes' means agree to float rounding.
func sameMeans(a, b []float64) bool {
	for k := range a {
		if math.Abs(a[k]-b[k]) > 1e-12*(1+math.Abs(a[k])) {
			return false
		}
	}
	return true
}
