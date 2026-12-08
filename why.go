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

// ErrNoCover is returned by Explain and SHAP for a model with a split whose
// child has no cover (zero or negative), as in a model saved before grove
// recorded node covers.
var ErrNoCover = errors.New("grove: model has a node with no cover; retrain to explain it")

// ErrNonFinite is returned by Explain and SHAP when Raw, Bias or a Delta of
// the explanation is NaN or infinite. Load accepts models that do this:
// covers or leaf values near the largest float overflow, and a cover share
// below the smallest float underflows to 0. Such a model's score and its
// explanation cannot be written as JSON, so callers should treat it as the
// model not being explainable, not retry.
var ErrNonFinite = errors.New("grove: the explanation is not finite (the model's covers or leaf values overflow or underflow)")

// Explain attributes class's raw score for x to the features on x's paths.
// At each split the path takes, the feature split on is credited with the
// change in the subtree's expected value, where a subtree's expected value is
// the cover-weighted mean of its leaves (the path attribution of Saabas). It
// is exact and additive, and fast, but it is not a Shapley value: a feature
// split on near the root can be credited with effects it shares with features
// below it. Use class 0 for Binary and Regression. It returns ErrNoCover for
// a model with a node that has no cover, and ErrNonFinite when the result is
// not finite.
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
	if !e.finite() {
		return nil, ErrNonFinite
	}
	sort.SliceStable(e.Contribs, func(i, j int) bool { return math.Abs(e.Contribs[i].Delta) > math.Abs(e.Contribs[j].Delta) })
	return e, nil
}

// finite reports whether Raw, Bias and every Delta are finite numbers.
func (e *Explanation) finite() bool {
	ok := func(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }
	if !ok(e.Raw) || !ok(e.Bias) {
		return false
	}
	for _, c := range e.Contribs {
		if !ok(c.Delta) {
			return false
		}
	}
	return true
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
// A probe walks again only the trees that split on f; the raw scores are
// still summed over every tree in order, so they equal a full pass bit for bit.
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
	r, _ := m.sweepFeature(m.newSweepBase(x, f), f, margin, nil)
	return r, nil
}

// sweepFeature is Sweep for a feature already checked, scored through base.
// prev is the scorer a previous call returned, or nil; it is reused for f, so
// a sweep of many features allocates one scorer. The scorer is returned.
func (m *Model) sweepFeature(base *sweepBase, f int, margin float64, prev *sweepScorer) (*SweepResult, *sweepScorer) {
	x := base.x
	ts := base.thresholds(f)
	usesF := len(ts) > 0

	sc := base.rescorer(prev, f)
	at := func(v float64) Regime {
		raw := sc.rawAt(v)
		cls, score := m.decide(raw, margin)
		return Regime{Raw: raw, Class: cls, Score: score}
	}
	res := &SweepResult{Feature: f, Name: m.featureName(f), Value: x[f]}
	lo := math.Inf(-1)
	for i := 0; i <= len(ts); i++ {
		var hi, probe float64
		switch {
		case i < len(ts):
			hi, probe = ts[i], ts[i] // Hi itself is inside (lo, hi]
		case len(ts) > 0:
			hi, probe = math.Inf(1), math.Nextafter(ts[len(ts)-1], math.Inf(1))
		default:
			hi = math.Inf(1)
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
	if usesF || x[f] != x[f] { // a missing value gets its regime even if no tree splits on f
		r := at(math.NaN())
		r.Missing, r.Lo, r.Hi = true, math.NaN(), math.NaN()
		res.Regimes = append(res.Regimes, r)
	}
	res.Current = slices.IndexFunc(res.Regimes, func(r Regime) bool { return r.Contains(x[f]) })
	return res, sc
}

// sweepBase is what a sweep of one input shares across features: each tree's
// leaf value for the input, and which trees split on each feature. Only the
// trees that split on the swept feature can change as it moves, so a probe
// walks just those. Each class's raw score is still summed over its trees in
// round order, starting from its base score, as rawScores does, so each
// probe's result is bit for bit what rawScores gives.
type sweepBase struct {
	m    *Model
	x    []float64
	leaf [][]float64 // per class, per round: that round's tree's value at x
	tree [][]*tree   // per class, per round: the tree
	uses [][]treeRef // per feature: the trees that split on it (round indexes leaf[class])
	ts   [][]float64 // per feature: every threshold it is split at; sorted and made unique by thresholds
}

// newSweepBase walks the trees once. Pass a feature to note the trees and
// thresholds of that feature only (what Sweep needs), or -1 for every feature
// (what Flips needs).
func (m *Model) newSweepBase(x []float64, only int) *sweepBase {
	b := &sweepBase{m: m, x: slices.Clone(x), leaf: make([][]float64, len(m.Base)), tree: make([][]*tree, len(m.Base)),
		uses: make([][]treeRef, m.NumFeature), ts: make([][]float64, m.NumFeature)}
	for c := range b.leaf {
		b.leaf[c] = make([]float64, 0, len(m.Rounds))
		b.tree[c] = make([]*tree, 0, len(m.Rounds))
	}
	for _, round := range m.Rounds {
		for c := range round {
			t := &round[c]
			r := len(b.leaf[c])
			b.leaf[c] = append(b.leaf[c], t.predict(b.x))
			b.tree[c] = append(b.tree[c], t)
			for _, n := range t.Nodes {
				if f := n.Feature; !n.Leaf && f >= 0 && f < len(b.uses) && (only < 0 || f == only) {
					if u := b.uses[f]; len(u) == 0 || u[len(u)-1] != (treeRef{r, c}) {
						b.uses[f] = append(u, treeRef{r, c})
					}
					b.ts[f] = append(b.ts[f], n.Threshold)
				}
			}
		}
	}
	return b
}

// thresholds is Model.thresholds for feature f, from the base's one pass.
func (b *sweepBase) thresholds(f int) []float64 {
	slices.Sort(b.ts[f])
	b.ts[f] = slices.Compact(b.ts[f])
	return b.ts[f]
}

// sweepScorer scores the input with feature f set to a probe value.
type sweepScorer struct {
	b    *sweepBase
	f    int
	xs   []float64   // the input; xs[f] is the probe
	leaf [][]float64 // the base's leaf values, those of the trees on f kept current
}

func (b *sweepBase) scorer(f int) *sweepScorer {
	s := &sweepScorer{b: b, f: f, xs: slices.Clone(b.x), leaf: make([][]float64, len(b.leaf))}
	for c := range b.leaf {
		s.leaf[c] = slices.Clone(b.leaf[c])
	}
	return s
}

// rescorer is a scorer for feature f, reusing s (nil: a new one). Reuse puts
// back what s's last feature's probes changed: its input value and the leaf
// values of the trees that split on it. Without that, the next feature would
// score with the previous feature's last probe.
func (b *sweepBase) rescorer(s *sweepScorer, f int) *sweepScorer {
	if s == nil {
		return b.scorer(f)
	}
	s.xs[s.f] = b.x[s.f]
	for _, u := range b.uses[s.f] {
		s.leaf[u.class][u.round] = b.leaf[u.class][u.round]
	}
	s.f = f
	return s
}

// rawAt is the model's raw scores for the input with feature f set to v, in a
// new slice.
func (s *sweepScorer) rawAt(v float64) []float64 {
	s.xs[s.f] = v
	for _, u := range s.b.uses[s.f] {
		s.leaf[u.class][u.round] = s.b.tree[u.class][u.round].predict(s.xs)
	}
	out := make([]float64, len(s.leaf))
	for c, vals := range s.leaf {
		acc := s.b.m.Base[c]
		for _, lv := range vals {
			acc += lv
		}
		out[c] = acc
	}
	return out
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
	if m.NumFeature > 0 {
		if len(x) < m.NumFeature {
			return nil, fmt.Errorf("grove: vector has %d features, model needs %d", len(x), m.NumFeature)
		}
		if margin != margin {
			return nil, errors.New("grove: margin is NaN")
		}
	}
	var base *sweepBase
	if m.NumFeature > 0 {
		base = m.newSweepBase(x, -1) // one pass over the trees serves every feature's sweep
	}
	var out []Flip
	var sc *sweepScorer
	for f := 0; f < m.NumFeature; f++ {
		var s *SweepResult
		s, sc = m.sweepFeature(base, f, margin, sc)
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
