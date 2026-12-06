package grove

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"sort"
)

// This file answers "why this prediction" for one input: whether the model
// can speak to it at all (Assess), which features moved the score (Explain),
// how the prediction changes along one feature (Sweep) and the smallest
// single-feature change that changes the class (Flips).

// Status is the outcome of Assess, ordered by precedence: when an input has
// issues of both kinds, OutsideScope wins.
type Status int

const (
	Determined   Status = iota // every feature the input's paths read is usable
	Unresolved                 // a feature the paths read is missing and the model never learned what missing means there
	OutsideScope               // a feature the paths read is outside the range training saw
)

func (s Status) String() string {
	switch s {
	case Determined:
		return "determined"
	case Unresolved:
		return "unresolved"
	case OutsideScope:
		return "outsideScope"
	}
	return fmt.Sprintf("Status(%d)", int(s))
}

// Issue is one reason an input is not Determined.
type Issue struct {
	Status  Status
	Feature int
	Name    string
	Value   float64
	Reason  string
}

// Assessment is the verdict of Assess: the overall status and every issue.
type Assessment struct {
	Status Status
	Issues []Issue
}

// ErrNoSchema is returned by Assess for a model saved before grove recorded
// feature ranges and learned-missing flags.
var ErrNoSchema = errors.New("grove: model has no feature ranges (saved by an older version); retrain to get them")

// Assess reports whether the model can speak to x. It walks the path x takes
// through every tree and looks only at the features those paths read, so a
// bad value in a feature that does not affect this prediction is not an
// issue. A value outside the training range of a feature the paths read is
// OutsideScope: trees extend their edge leaves flat past the data, so the
// model has no evidence there. A missing value at a node whose missing
// direction training never saw (no missing values reached it) is Unresolved:
// the direction taken is a default, not something learned. A vector shorter
// than NumFeature is Unresolved.
func (m *Model) Assess(x []float64) (Assessment, error) {
	if m.Ranges == nil {
		return Assessment{}, ErrNoSchema
	}
	if len(x) < m.NumFeature {
		return Assessment{Status: Unresolved, Issues: []Issue{{
			Status: Unresolved, Feature: -1,
			Reason: fmt.Sprintf("vector has %d features, model needs %d", len(x), m.NumFeature),
		}}}, nil
	}
	seen := map[[2]int]bool{} // (feature, status) already reported
	var a Assessment
	add := func(st Status, f int, reason string) {
		if seen[[2]int{f, int(st)}] {
			return
		}
		seen[[2]int{f, int(st)}] = true
		a.Issues = append(a.Issues, Issue{Status: st, Feature: f, Name: m.featureName(f), Value: x[f], Reason: reason})
		a.Status = max(a.Status, st)
	}
	for _, round := range m.Rounds {
		for c := range round {
			t := &round[c]
			i := 0
			for !t.Nodes[i].Leaf {
				n := &t.Nodes[i]
				v := x[n.Feature]
				goLeft := n.DefaultLeft
				if v == v {
					goLeft = v <= n.Threshold
					if r := m.Ranges[n.Feature]; r.Seen == 0 {
						add(OutsideScope, n.Feature, "training never saw a value for this feature")
					} else if v < r.Lo {
						add(OutsideScope, n.Feature, fmt.Sprintf("below training minimum %g", r.Lo))
					} else if v > r.Hi {
						add(OutsideScope, n.Feature, fmt.Sprintf("above training maximum %g", r.Hi))
					}
				} else if !n.MissLearned {
					add(Unresolved, n.Feature, "missing, and training never saw it missing where this path reads it")
				}
				if goLeft {
					i = n.Left
				} else {
					i = n.Right
				}
			}
		}
	}
	sort.SliceStable(a.Issues, func(i, j int) bool {
		if a.Issues[i].Status != a.Issues[j].Status {
			return a.Issues[i].Status > a.Issues[j].Status
		}
		return a.Issues[i].Feature < a.Issues[j].Feature
	})
	return a, nil
}

// PredictChecked is Predict together with Assess, for callers that must not
// act on a prediction the model cannot support.
func (m *Model) PredictChecked(x []float64) ([]float64, Assessment, error) {
	a, err := m.Assess(x)
	if err != nil {
		return nil, a, err
	}
	return m.Predict(x), a, nil
}

func (m *Model) featureName(f int) string {
	if f >= 0 && f < len(m.FeatureNames) {
		return m.FeatureNames[f]
	}
	return fmt.Sprintf("f%d", f)
}

// ---- Explain ---------------------------------------------------------------

// Contribution is how much one feature moved one class's raw score.
type Contribution struct {
	Feature int
	Name    string
	Value   float64 // the input's value (NaN if missing)
	Delta   float64 // change in raw score attributed to this feature
}

// Explanation splits one class's raw score into a bias and per-feature
// contributions: Raw == Bias + the sum of every Delta (up to float rounding).
// For Binary the raw score is the log-odds of class 1; for Multiclass it is
// the class's softmax input; for Regression it is the predicted value.
type Explanation struct {
	Class    int
	Raw      float64
	Bias     float64        // Base plus each tree's expected value over its training rows
	Contribs []Contribution // non-zero only, largest |Delta| first
}

// ErrNoCover is returned by Explain for a model saved before grove recorded
// node covers.
var ErrNoCover = errors.New("grove: model has no node covers (saved by an older version); retrain to explain it")

// Explain attributes class's raw score for x to the features on x's paths.
// At each split the path takes, the feature split on is credited with the
// change in the subtree's expected value, where a subtree's expected value is
// the cover-weighted mean of its leaves (the path attribution of Saabas). It
// is exact and additive, and fast, but it is not a Shapley value: a feature
// split on near the root can be credited with effects it shares with features
// below it. Use class 0 for Binary and Regression.
func (m *Model) Explain(x []float64, class int) (*Explanation, error) {
	if len(x) < m.NumFeature {
		return nil, fmt.Errorf("grove: vector has %d features, model needs %d", len(x), m.NumFeature)
	}
	if class < 0 || class >= m.NumClass {
		return nil, fmt.Errorf("grove: class %d out of range [0,%d)", class, m.NumClass)
	}
	delta := make([]float64, m.NumFeature)
	e := &Explanation{Class: class, Bias: m.Base[class]}
	for _, round := range m.Rounds {
		t := &round[class]
		ev, err := expected(t)
		if err != nil {
			return nil, err
		}
		e.Bias += ev[0]
		i := 0
		for !t.Nodes[i].Leaf {
			n := &t.Nodes[i]
			v := x[n.Feature]
			next := n.Right
			if (v == v && v <= n.Threshold) || (v != v && n.DefaultLeft) {
				next = n.Left
			}
			delta[n.Feature] += ev[next] - ev[i]
			i = next
		}
	}
	e.Raw = m.rawScores(x)[class]
	for f, d := range delta {
		if d != 0 {
			e.Contribs = append(e.Contribs, Contribution{Feature: f, Name: m.featureName(f), Value: x[f], Delta: d})
		}
	}
	sort.SliceStable(e.Contribs, func(i, j int) bool { return math.Abs(e.Contribs[i].Delta) > math.Abs(e.Contribs[j].Delta) })
	return e, nil
}

// expected returns each node's expected value: a leaf's own value, an internal
// node's cover-weighted mean of its children. Children follow their parent in
// the node array, so one backward pass suffices.
func expected(t *tree) ([]float64, error) {
	ev := make([]float64, len(t.Nodes))
	for i := len(t.Nodes) - 1; i >= 0; i-- {
		n := &t.Nodes[i]
		if n.Leaf {
			ev[i] = n.Value
			continue
		}
		cl, cr := t.Nodes[n.Left].Cover, t.Nodes[n.Right].Cover
		if cl <= 0 || cr <= 0 {
			return nil, ErrNoCover
		}
		ev[i] = (cl*ev[n.Left] + cr*ev[n.Right]) / (cl + cr)
	}
	return ev, nil
}

// ---- Sweep -----------------------------------------------------------------

// Regime is a stretch of one feature's values over which the model's output
// is constant, the other features held fixed. It covers Lo < v <= Hi, where
// Lo may be -Inf and Hi +Inf; or, when Missing is set, the feature missing.
type Regime struct {
	Lo, Hi  float64
	Missing bool
	Raw     []float64 // per-class raw scores, as rawScores returns them
	Class   int       // the decided class (always 0 for Regression)
	Score   float64   // Binary: P(class 1); Multiclass: P(Class); Regression: the value
}

// Contains reports whether value v falls in the regime.
func (r Regime) Contains(v float64) bool {
	if v != v {
		return r.Missing
	}
	return !r.Missing && (v > r.Lo || math.IsInf(r.Lo, -1)) && v <= r.Hi
}

// SweepResult is the exact output of the model along one feature.
type SweepResult struct {
	Feature int
	Name    string
	Value   float64  // the input's value of the feature
	Regimes []Regime // ascending; the missing regime, if any, is last
	Current int      // index of the regime holding Value
}

// Sweep returns every regime of feature f for input x, the other features
// held at their values in x. It is exact: a tree compares a feature only with
// its split thresholds, so between two adjacent thresholds every tree routes
// x the same way and the output cannot change. Each regime is scored at a
// point inside it, and adjacent regimes with identical raw scores are merged.
// margin is the Binary decision threshold on the raw score: class 1 when
// raw >= margin. 0 is P(class 1) >= 0.5, what PredictClass uses; Margin turns
// a probability cut into a margin, and TuneCut returns one. It is ignored for
// Multiclass (argmax) and Regression.
func (m *Model) Sweep(x []float64, f int, margin float64) (*SweepResult, error) {
	if len(x) < m.NumFeature {
		return nil, fmt.Errorf("grove: vector has %d features, model needs %d", len(x), m.NumFeature)
	}
	if f < 0 || f >= m.NumFeature {
		return nil, fmt.Errorf("grove: feature %d out of range [0,%d)", f, m.NumFeature)
	}
	if margin != margin {
		return nil, errors.New("grove: margin is NaN")
	}
	ts := m.thresholds(f)
	usesF := len(ts) > 0

	xs := slices.Clone(x)
	at := func(v float64) Regime {
		xs[f] = v
		raw := m.rawScores(xs)
		cls, score := m.decide(raw, margin)
		return Regime{Raw: raw, Class: cls, Score: score}
	}
	res := &SweepResult{Feature: f, Name: m.featureName(f), Value: x[f]}
	lo := math.Inf(-1)
	for i := 0; i <= len(ts); i++ {
		hi, probe := math.Inf(1), math.Inf(1)
		if i < len(ts) {
			hi, probe = ts[i], ts[i] // Hi itself is inside (lo, hi]
		} else if len(ts) > 0 {
			probe = math.Nextafter(ts[len(ts)-1], math.Inf(1))
		} else {
			probe = 0
		}
		r := at(probe)
		r.Lo, r.Hi = lo, hi
		if k := len(res.Regimes); k > 0 && slices.Equal(res.Regimes[k-1].Raw, r.Raw) {
			res.Regimes[k-1].Hi = hi
		} else {
			res.Regimes = append(res.Regimes, r)
		}
		lo = hi
	}
	if usesF {
		r := at(math.NaN())
		r.Missing, r.Lo, r.Hi = true, math.NaN(), math.NaN()
		res.Regimes = append(res.Regimes, r)
	}
	res.Current = -1
	for i, r := range res.Regimes {
		if r.Contains(x[f]) {
			res.Current = i
			break
		}
	}
	if res.Current < 0 { // only a missing value for a feature no tree splits on gets here
		r := at(math.NaN())
		r.Missing, r.Lo, r.Hi = true, math.NaN(), math.NaN()
		res.Regimes = append(res.Regimes, r)
		res.Current = len(res.Regimes) - 1
	}
	return res, nil
}

// thresholds is every value any tree compares feature f with, ascending and
// without repeats. Between two adjacent ones no tree can route a row differently
// on f, so the model's output is constant there.
func (m *Model) thresholds(f int) []float64 {
	var ts []float64
	for _, round := range m.Rounds {
		for c := range round {
			for _, n := range round[c].Nodes {
				if !n.Leaf && n.Feature == f {
					ts = append(ts, n.Threshold)
				}
			}
		}
	}
	slices.Sort(ts)
	return slices.Compact(ts)
}

// Margin converts a Binary probability cut to the raw-score threshold the
// tools compare against: class 1 when raw >= Margin(cut). 0 means 0.5, as
// does 0.5 itself.
func Margin(cut float64) (float64, error) {
	if cut == 0 {
		return 0, nil
	}
	if !(cut > 0 && cut < 1) {
		return 0, fmt.Errorf("grove: cut %g not in (0,1)", cut)
	}
	return math.Log(cut / (1 - cut)), nil
}

// decide turns raw scores into a class and a score.
func (m *Model) decide(raw []float64, margin float64) (int, float64) {
	switch {
	case m.Objective == Regression:
		return 0, raw[0]
	case m.NumClass == 1:
		p := sigmoid(raw[0])
		if raw[0] >= margin {
			return 1, p
		}
		return 0, p
	}
	prob := make([]float64, m.NumClass)
	softmax(raw, prob)
	best := argmax(raw)
	return best, prob[best]
}

// ---- Flips -----------------------------------------------------------------

// Move is a stretch of one feature's values, (Lo, Hi], over which the
// decided class differs from the input's. As a move down from the input's
// value, Hi is the nearest value that flips; as a move up, the nearest
// flipping values are just above Lo. Values past the far end may flip back.
type Move struct {
	Lo, Hi float64
	To     int     // the class reached
	Score  float64 // the score there, as Regime.Score (for a merged Fills stretch, at its low end)
}

// Flip is, for one feature, the nearest class-changing move in each
// direction, whether making the feature missing changes the class, and, when
// the input's value is missing, every stretch of values that would.
type Flip struct {
	Feature int
	Name    string
	Value   float64
	Down    *Move // nil: no lower value changes the class
	Up      *Move // nil: no higher value changes the class
	// Missing is the class when the feature is missing, if different from
	// the current one; -1 otherwise.
	Missing int
	// Fills is set when the input's value is missing: every stretch of values
	// that, filled in, changes the class, ascending.
	Fills []Move
	// Distance is the smaller of the two moves' distances from Value,
	// divided by the feature's training range (Hi-Lo) when the model has
	// ranges and the range is not empty; +Inf when neither move exists or
	// the value is missing. Flips sorts on it.
	Distance float64
}

// Flips returns, for every feature, the nearest single-feature changes that
// change x's decided class, nearest first. Each comes from Sweep, so it is
// exact. It changes one feature at a time; the smallest change across several
// features together is not searched. margin is as in Sweep. Regression models
// have no class to flip and return an error.
func (m *Model) Flips(x []float64, margin float64) ([]Flip, error) {
	if m.Objective == Regression {
		return nil, errors.New("grove: regression has no class to flip")
	}
	var out []Flip
	for f := 0; f < m.NumFeature; f++ {
		s, err := m.Sweep(x, f, margin)
		if err != nil {
			return nil, err
		}
		cur := s.Regimes[s.Current]
		fl := Flip{Feature: f, Name: s.Name, Value: x[f], Missing: -1, Distance: math.Inf(1)}
		var ordered []Regime // the non-missing regimes, ascending
		ci := -1
		for i, r := range s.Regimes {
			if r.Missing {
				if r.Class != cur.Class && !cur.Missing {
					fl.Missing = r.Class
				}
				continue
			}
			if i == s.Current {
				ci = len(ordered)
			}
			ordered = append(ordered, r)
		}
		move := func(r Regime) *Move { return &Move{Lo: r.Lo, Hi: r.Hi, To: r.Class, Score: r.Score} }
		if ci < 0 { // the value is missing: which values, filled in, flip it
			for _, r := range ordered {
				if r.Class == cur.Class {
					continue
				}
				if k := len(fl.Fills); k > 0 && fl.Fills[k-1].Hi == r.Lo && fl.Fills[k-1].To == r.Class {
					fl.Fills[k-1].Hi = r.Hi // same class, adjacent: one stretch
					continue
				}
				fl.Fills = append(fl.Fills, *move(r))
			}
		} else { // a value is present: look either way from it
			for j := ci - 1; j >= 0; j-- {
				if r := ordered[j]; r.Class != cur.Class {
					fl.Down = move(r)
					break
				}
			}
			for j := ci + 1; j < len(ordered); j++ {
				if r := ordered[j]; r.Class != cur.Class {
					fl.Up = move(r)
					break
				}
			}
			d := math.Inf(1)
			if fl.Down != nil {
				d = x[f] - fl.Down.Hi
			}
			if fl.Up != nil {
				d = min(d, fl.Up.Lo-x[f])
			}
			if f < len(m.Ranges) && m.Ranges[f].Seen > 0 && m.Ranges[f].Hi > m.Ranges[f].Lo {
				d /= m.Ranges[f].Hi - m.Ranges[f].Lo
			}
			fl.Distance = d
		}
		out = append(out, fl)
	}
	sort.SliceStable(out, func(i, j int) bool { return out[i].Distance < out[j].Distance })
	return out, nil
}
