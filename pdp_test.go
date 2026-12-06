package grove

import (
	"math"
	"math/rand"
	"slices"
	"testing"
)

// meanOutput is the oracle: the mean of the production Predict with feature f
// set to v on every row.
func meanOutput(m *Model, X [][]float64, f int, v float64) []float64 {
	var mean []float64
	for _, x := range X {
		out := m.Predict(with(x, f, v))
		if mean == nil {
			mean = make([]float64, len(out))
		}
		for k, o := range out {
			mean[k] += o
		}
	}
	for k := range mean {
		mean[k] /= float64(len(X))
	}
	return mean
}

// meansNear reports whether two means agree to the rounding of summing leaves in a
// different order: far tighter than any routing mistake would leave.
func meansNear(a, b []float64) bool {
	if len(a) != len(b) {
		return false
	}
	for k := range a {
		if math.Abs(a[k]-b[k]) > 1e-12 {
			return false
		}
	}
	return true
}

// regimeAt is the regime of pd holding v (NaN: the missing regime).
func regimeAt(pd *PartialDependence, v float64) *PDRegime {
	for i := range pd.Regimes {
		r := &pd.Regimes[i]
		if math.IsNaN(v) {
			if r.Missing {
				return r
			}
			continue
		}
		if !r.Missing && (v > r.Lo || math.IsInf(r.Lo, -1)) && v <= r.Hi {
			return r
		}
	}
	return nil
}

// TestPartialDependenceIsExact probes every regime, at its edges and at points
// other than the one PartialDependence scored it at, with the production
// Predict, and checks the regimes tile the line with no two neighbours alike.
func TestPartialDependenceIsExact(t *testing.T) {
	rng := rand.New(rand.NewSource(5))
	for _, nm := range whyModels(t) {
		m := nm.m
		X := make([][]float64, 60)
		for i := range X {
			X[i] = slices.Clone(nm.X[rng.Intn(len(nm.X))])
			if i%2 == 1 { // half the rows sit exactly on a threshold of some feature, where <= and < disagree
				g := rng.Intn(m.NumFeature)
				if ts := thresholds(m, g); len(ts) > 0 {
					X[i][g] = ts[rng.Intn(len(ts))]
				}
			}
		}
		for f := 0; f < m.NumFeature; f++ {
			pd, err := m.PartialDependence(X, f)
			if err != nil {
				t.Fatal(err)
			}
			tag := nm.name + " f" + string(rune('0'+f))
			if pd.Feature != f || pd.Rows != len(X) || pd.Name != m.featureName(f) {
				t.Fatalf("%s: header %+v", tag, pd)
			}
			ts := thresholds(m, f)
			var line []PDRegime
			for i, r := range pd.Regimes {
				if r.Missing != (i == len(pd.Regimes)-1 && len(ts) > 0) {
					t.Fatalf("%s: regime %d missing=%v, thresholds %d", tag, i, r.Missing, len(ts))
				}
				if !r.Missing {
					line = append(line, r)
				}
			}
			if !math.IsInf(line[0].Lo, -1) || !math.IsInf(line[len(line)-1].Hi, 1) {
				t.Fatalf("%s: regimes do not cover the line", tag)
			}
			for i := 1; i < len(line); i++ {
				if line[i-1].Hi != line[i].Lo || sameMeans(line[i-1].Mean, line[i].Mean) {
					t.Fatalf("%s: regimes %d and %d not contiguous or not merged", tag, i-1, i)
				}
			}
			if len(ts) == 0 && len(pd.Regimes) != 1 {
				t.Fatalf("%s: a feature no tree splits on has %d regimes, want 1", tag, len(pd.Regimes))
			}

			// Probe: every threshold, just past it, the middle of each gap, the
			// ends, a few random values, and missing.
			probes := []float64{math.NaN(), -1e9, 1e9, 0}
			for i, th := range ts {
				probes = append(probes, th, math.Nextafter(th, math.Inf(1)), math.Nextafter(th, math.Inf(-1)))
				if i > 0 {
					probes = append(probes, (ts[i-1]+th)/2)
				}
			}
			for k := 0; k < 20; k++ {
				probes = append(probes, rng.NormFloat64()*50)
			}
			for _, v := range probes {
				r := regimeAt(pd, v)
				if r == nil {
					if math.IsNaN(v) && len(ts) == 0 {
						continue // no tree splits on f: a missing value is just another value
					}
					t.Fatalf("%s: no regime holds %g", tag, v)
				}
				if want := meanOutput(m, X, f, v); !meansNear(r.Mean, want) {
					t.Fatalf("%s: at %g the regime says %v, the mean of Predict is %v", tag, v, r.Mean, want)
				}
			}
			if len(ts) == 0 {
				// One regime holds every value, a missing one too.
				if want := meanOutput(m, X, f, math.NaN()); !meansNear(pd.Regimes[0].Mean, want) {
					t.Fatalf("%s: unused feature's regime %v, missing gives %v", tag, pd.Regimes[0].Mean, want)
				}
			}
		}
	}
}

// For one row the average is that row's own sweep: the two share nothing but
// the thresholds, so they check each other.
func TestPartialDependenceOfOneRowIsItsSweep(t *testing.T) {
	rng := rand.New(rand.NewSource(8))
	for _, nm := range whyModels(t) {
		m := nm.m
		for k := 0; k < 10; k++ {
			x := nm.X[rng.Intn(len(nm.X))]
			for f := 0; f < m.NumFeature; f++ {
				pd, err := m.PartialDependence([][]float64{x}, f)
				if err != nil {
					t.Fatal(err)
				}
				s, err := m.Sweep(x, f, 0)
				if err != nil {
					t.Fatal(err)
				}
				for _, v := range []float64{math.NaN(), -5, 0, 30, 61, 100, rng.Float64() * 100} {
					var sw *Regime
					for i := range s.Regimes {
						if s.Regimes[i].Contains(v) {
							sw = &s.Regimes[i]
							break
						}
					}
					r := regimeAt(pd, v)
					if sw == nil || r == nil {
						continue // a missing value for a feature no tree splits on
					}
					// Sweep's Score is P(class 1), the value, or P(decided class).
					got := r.Mean[0]
					if m.NumClass > 1 {
						got = r.Mean[sw.Class]
					}
					if math.Abs(got-sw.Score) > 1e-12 {
						t.Fatalf("%s f%d at %g: dependence %g, sweep %g", nm.name, f, v, got, sw.Score)
					}
				}
			}
		}
	}
}

func TestPartialDependenceRefusalsAndPurity(t *testing.T) {
	nm := whyModels(t)[0]
	m, X := nm.m, nm.X[:20]
	before := make([][]float64, len(X))
	for i := range X {
		before[i] = slices.Clone(X[i])
	}
	if _, err := m.PartialDependence(X, 0); err != nil {
		t.Fatal(err)
	}
	for i := range X {
		if !slices.EqualFunc(X[i], before[i], func(a, b float64) bool { return a == b || (math.IsNaN(a) && math.IsNaN(b)) }) {
			t.Fatalf("PartialDependence changed row %d", i)
		}
	}
	for name, run := range map[string]func() error{
		"no rows":       func() error { _, e := m.PartialDependence(nil, 0); return e },
		"feature below": func() error { _, e := m.PartialDependence(X, -1); return e },
		"feature above": func() error { _, e := m.PartialDependence(X, m.NumFeature); return e },
		"short row":     func() error { _, e := m.PartialDependence([][]float64{X[0], {1, 2}}, 0); return e },
	} {
		if run() == nil {
			t.Errorf("%s: no error", name)
		}
	}
}
