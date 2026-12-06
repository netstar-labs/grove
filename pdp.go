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
// the value for Regression.
//
// It is exact for the rows given, not sampled along the feature: a tree
// compares f only with its split thresholds (the same ones Sweep uses), so
// between two adjacent thresholds every row routes the same way and the average
// cannot change. Each regime is scored at a point inside it, and adjacent
// regimes with identical means are merged. A regime for f missing comes last
// when any tree splits on f. The cost is rows times regimes times one
// prediction.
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
	ts := m.thresholds(f)
	xs := make([][]float64, len(X))
	for i, x := range X {
		xs[i] = slices.Clone(x)
	}
	at := func(v float64) []float64 {
		var mean []float64
		for _, x := range xs {
			x[f] = v
			out := m.Predict(x)
			if mean == nil {
				mean = make([]float64, len(out))
			}
			for k, o := range out {
				mean[k] += o
			}
		}
		for k := range mean {
			mean[k] /= float64(len(xs))
		}
		return mean
	}
	res := &PartialDependence{Feature: f, Name: m.featureName(f), Rows: len(X)}
	lo := math.Inf(-1)
	for i := 0; i <= len(ts); i++ {
		hi, probe := math.Inf(1), 0.0
		switch {
		case i < len(ts):
			hi, probe = ts[i], ts[i] // Hi itself is inside (lo, hi]
		case len(ts) > 0:
			probe = math.Nextafter(ts[len(ts)-1], math.Inf(1))
		}
		mean := at(probe)
		if k := len(res.Regimes); k > 0 && slices.Equal(res.Regimes[k-1].Mean, mean) {
			res.Regimes[k-1].Hi = hi
		} else {
			res.Regimes = append(res.Regimes, PDRegime{Lo: lo, Hi: hi, Mean: mean})
		}
		lo = hi
	}
	if len(ts) > 0 {
		res.Regimes = append(res.Regimes, PDRegime{Lo: math.NaN(), Hi: math.NaN(), Missing: true, Mean: at(math.NaN())})
	}
	return res, nil
}
