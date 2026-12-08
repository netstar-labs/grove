package grove

import (
	"cmp"
	"errors"
	"fmt"
	"math"
	"slices"
	"sort"
)

// This file answers "what is the smallest change that gets this input a
// different verdict?" across up to two features at once. Flips answers it
// one feature at a time; a verdict often needs two things to change together.
//
// Exactness comes from the same fact Sweep uses: a tree compares a feature
// only with its split thresholds. For two features f and g, the thresholds
// cut the (f, g) plane into a grid of cells, and inside a cell every tree
// routes the input the same way, so the verdict and the Assess status are
// constant there. The cheapest point of a cell is its corner nearest the
// input. Scoring every cell at once and confirming those that reach the class
// cheapest first makes the first one accepted the cheapest for that pair. Pairs whose trees cannot reach the class whatever
// f and g are, and pairs no cheaper than a change to one of their features
// alone, are skipped.

// FeatureRule constrains how Counterfactuals may change one feature.
type FeatureRule struct {
	Fixed    bool     // never change it (an age, a country: things the subject cannot change)
	Dir      int      // +1: only increase it; -1: only decrease it; 0: either
	Min, Max *float64 // the values it may take, inside the training range
	Weight   float64  // cost per unit of scaled distance; 0 means 1. Larger is harder to change
}

// CounterfactualOptions controls Counterfactuals. The zero value is usable:
// any other class, up to two features, five answers.
type CounterfactualOptions struct {
	Margin float64 // Binary decision threshold on the raw score, as in Sweep
	// Target is the class to reach; nil means any class other than x's.
	Target *int
	// MaxFeatures is how many features may change together: 1 or 2 (0 means 2).
	MaxFeatures int
	// N is how many answers to return, cheapest first, each over a different
	// set of features (0 means 5).
	N     int
	Rules map[int]FeatureRule // by feature index
	// AllowUndetermined also accepts changed inputs whose Assess status is not
	// Determined. By default an answer must be one the model has evidence for.
	AllowUndetermined bool
	// MaxEval bounds the work: how many changed inputs are scored (0 means
	// 100,000,000; a pair of features costs one per combination of their
	// moves). The search never scores more than MaxEval. When it needs more,
	// the result says Complete false; a budget equal to the work is enough.
	MaxEval int
}

// Change is one feature's part of a counterfactual: from its value in the
// input to To, the value nearest the input that, with the counterfactual's
// other change, reaches the class. (Lo, Hi] is the stretch between the trees'
// thresholds holding To: any value in it inside the training range does the
// same, the other change held. A value outside the training range comes back
// to its nearest end, sometimes without crossing a threshold, because the
// model has no evidence out there.
type Change struct {
	Feature  int
	Name     string
	From, To float64
	Lo, Hi   float64
}

// Counterfactual is one way to reach the class: the changes, the class and
// score they reach (Score as in Regime), their cost, and the Assess status of
// the changed input.
type Counterfactual struct {
	Changes []Change
	Class   int
	Score   float64
	Cost    float64
	Status  Status
}

// CounterfactualResult is the input's own class and the answers, cheapest
// first. Complete reports that the search ran to the end, so Found is exactly
// the N cheapest; when false, the search needed more than MaxEval, visited more
// than 16 million pairs of features, or met a pair whose grid was too big to
// build, and cheaper answers may exist.
type CounterfactualResult struct {
	Class     int
	Found     []Counterfactual
	Complete  bool
	Evaluated int
}

// cfMove is one candidate value for one feature: interval (lo, hi] of its
// thresholds, the nearest allowed value to in it, and the cost of moving there.
type cfMove struct {
	lo, hi, to, cost float64
}

type treeRef struct{ round, class int }

// Counterfactuals finds the cheapest changes to at most two features that
// give x a different decided class (or opts.Target). The cost of a change is
// its distance as a share of the feature's training range, times the
// feature's weight, summed over the changed features. Values stay inside the
// training range and the rules; a missing value is never changed or filled
// (Flips lists fills). It needs a model with ranges (ErrNoSchema otherwise)
// and a classifier, and refuses a tree deeper than 100,000 levels (only a
// crafted file has one).
func (m *Model) Counterfactuals(x []float64, opts CounterfactualOptions) (*CounterfactualResult, error) {
	if m.Objective == Regression {
		return nil, errors.New("grove: regression has no class to change")
	}
	if len(x) < m.NumFeature {
		return nil, fmt.Errorf("grove: vector has %d features, model needs %d", len(x), m.NumFeature)
	}
	if len(m.Ranges) != m.NumFeature {
		return nil, ErrNoSchema
	}
	if opts.Margin != opts.Margin {
		return nil, errors.New("grove: margin is NaN")
	}
	maxF, n, budget := opts.MaxFeatures, opts.N, opts.MaxEval
	if maxF == 0 {
		maxF = 2
	}
	if maxF < 1 || maxF > 2 {
		return nil, fmt.Errorf("grove: MaxFeatures %d not 1 or 2", maxF)
	}
	if n == 0 {
		n = 5
	}
	if budget == 0 {
		budget = 100_000_000
	}
	if n < 0 || budget < 0 {
		return nil, errors.New("grove: N and MaxEval must not be negative")
	}
	for f, r := range opts.Rules {
		if f < 0 || f >= m.NumFeature {
			return nil, fmt.Errorf("grove: rule for feature %d out of range [0,%d)", f, m.NumFeature)
		}
		if r.Dir < -1 || r.Dir > 1 || r.Weight < 0 || r.Weight != r.Weight || math.IsInf(r.Weight, 0) {
			return nil, fmt.Errorf("grove: rule for feature %d: dir must be -1, 0 or 1 and weight finite and not negative", f)
		}
		if (r.Min != nil && *r.Min != *r.Min) || (r.Max != nil && *r.Max != *r.Max) {
			return nil, fmt.Errorf("grove: rule for feature %d: min or max is NaN", f)
		}
	}
	nc := m.numLabels()
	cur, _ := m.decide(m.rawScores(x), opts.Margin)
	if t := opts.Target; t != nil && (*t < 0 || *t >= nc || *t == cur) {
		return nil, fmt.Errorf("grove: target class %d: must be another class in [0,%d)", *t, nc)
	}
	if err := m.checkDepth(-1); err != nil {
		return nil, err
	}
	s := &cfSearch{m: m, x: x, opts: opts, cur: cur, n: n, budget: budget, res: &CounterfactualResult{Class: cur}}
	if err := s.prepare(); err != nil {
		return nil, err
	}

	single := make([]float64, m.NumFeature) // cheapest single change per feature, +Inf if none found
	for f := range single {
		single[f] = math.Inf(1)
		if s.over() {
			break
		}
		if c, ok := s.searchOne(f); ok {
			single[f] = c
		}
	}
	if maxF == 2 {
		s.searchPairs(single)
	}
	s.res.Complete = !s.over() && !s.skip
	return s.res, nil
}

// searchPairs tries the pairs of features that have moves, cheapest possible
// pair first, so the bound tightens early and prunes the rest. A pair's lower
// bound is the sum of its two features' cheapest moves. The pairs are made one
// at a time from a heap, in the order of a stable sort by that bound (ties by
// feature indexes), so none is listed before the search reaches it and none is
// made once the budget is spent or the bound rules out the rest.
func (s *cfSearch) searchPairs(single []float64) {
	if s.over() {
		return
	}
	var order []int // the features with moves, cheapest first move first, ties by index
	for f := range s.moves {
		if len(s.moves[f]) > 0 {
			order = append(order, f)
		}
	}
	first := func(f int) float64 { return s.moves[f][0].cost }
	slices.SortFunc(order, func(a, b int) int { return cmp.Or(cmp.Compare(first(a), first(b)), cmp.Compare(a, b)) })
	// An entry is the pair of positions p < q in order. Along q the bound only
	// rises and the indexes only rise, so each entry's successor (p, q+1) is
	// never ahead of it, and the heap yields pairs in the sorted order.
	type entry struct {
		p, q   int
		lb     float64
		lo, hi int // the pair's feature indexes, lo < hi
	}
	mk := func(p, q int) entry {
		f, g := order[p], order[q]
		return entry{p, q, first(f) + first(g), min(f, g), max(f, g)}
	}
	less := func(a, b entry) bool {
		return a.lb < b.lb || (a.lb == b.lb && (a.lo < b.lo || (a.lo == b.lo && a.hi < b.hi)))
	}
	var h []entry
	for p := 0; p+1 < len(order); p++ {
		h = append(h, mk(p, p+1))
	}
	down := func(i int) {
		for {
			c := 2*i + 1
			if c >= len(h) {
				return
			}
			if c+1 < len(h) && less(h[c+1], h[c]) {
				c++
			}
			if !less(h[c], h[i]) {
				return
			}
			h[i], h[c] = h[c], h[i]
			i = c
		}
	}
	for i := len(h)/2 - 1; i >= 0; i-- {
		down(i)
	}
	for len(h) > 0 {
		e := h[0]
		if s.over() || e.lb >= s.bound() {
			return
		}
		if s.pairs++; s.pairs > maxPairVisits {
			s.out = true // like a spent budget, but not charged to Evaluated
			return
		}
		if e.q+1 < len(order) {
			h[0] = mk(e.p, e.q+1)
		} else {
			h[0] = h[len(h)-1]
			h = h[:len(h)-1]
		}
		down(0)
		s.searchPair(e.lo, e.hi, min(single[e.lo], single[e.hi]))
	}
}

// maxPairVisits bounds how many pairs of features one search visits. It is
// counted apart from Evaluated, which stays one per grid cell. A visit is cheap
// but not free (a clone of the base scores and a bound over the pair's trees), so
// with about 1e5 features that have moves the pair walk alone would run for
// minutes. A search that reaches the cap stops with Complete false.
var maxPairVisits = 1 << 24

// maxGridCells bounds one pair's grid: the classes times (I+1)(J+1) floats of
// difference array, for I and J moves of the two features, and as many scores
// again. It is about 128 MiB of float64 for each of the two, more than any pair
// of a binary model needs (I = J = 4000), and it is what stops a model with
// thousands of classes from needing gigabytes in one request: every class's
// layer is needed to find the argmax, so the grid grows with the class count
// while the budget (I*J, one per cell) does not. A pair over the cap is left
// out and the search reports Complete false; the answers it finds are unchanged.
var maxGridCells = 1 << 24

// cfSearch is the state of one Counterfactuals call.
type cfSearch struct {
	m      *Model
	x      []float64
	opts   CounterfactualOptions
	cur, n int
	budget int
	res    *CounterfactualResult
	moves  [][]cfMove              // per feature, cheapest first; nil when it cannot change
	allow  [][2]float64            // per feature, the values it may take
	unit   []float64               // per feature, the cost of a unit change: weight / scale
	uses   [][]treeRef             // per feature, the trees that split on it
	splits []map[treeRef][]float64 // per feature, each such tree's thresholds on it, sorted
	xs     []float64               // scratch input
	raw    []float64               // scratch scores
	mark   []bool                  // scratch for involved, per tree
	diff   []float64               // scratch for grid: the difference arrays
	cells  []float64               // scratch for grid: the scores it returns, valid until the next call
	out    bool                    // the budget ran out
	skip   bool                    // a pair was left out for its grid's size, so the search is not complete
	pairs  int                     // pairs visited so far, counted apart from res.Evaluated
	raw0   []float64               // x's raw scores, computed once; baseWithout clones it per call
}

func (s *cfSearch) over() bool { return s.out }

// spend counts n more evaluated inputs against the budget and reports whether
// they fit. It is called before the work, so the search never scores more than
// MaxEval inputs, and it marks the budget as run out only when work is still
// needed: a search that finishes exactly on its budget is complete.
func (s *cfSearch) spend(n int) bool {
	if s.res.Evaluated+n > s.budget {
		s.out = true
		return false
	}
	s.res.Evaluated += n
	return true
}

// bound is the cost an answer must beat: the N-th cheapest so far.
func (s *cfSearch) bound() float64 {
	if len(s.res.Found) < s.n {
		return math.Inf(1)
	}
	return s.res.Found[s.n-1].Cost
}

// maxCost bounds one change's cost, so that a pair's sum stays finite and
// every comparison with the bound means what it says.
const maxCost = math.MaxFloat64 / 4

// prepare lists each feature's trees and candidate moves.
func (s *cfSearch) prepare() error {
	m := s.m
	s.uses = make([][]treeRef, m.NumFeature)
	s.splits = make([]map[treeRef][]float64, m.NumFeature)
	ts := make([][]float64, m.NumFeature)
	for r, round := range m.Rounds {
		for c := range round {
			tr := treeRef{r, c}
			for _, nd := range round[c].Nodes {
				if nd.Leaf {
					continue
				}
				f := nd.Feature
				ts[f] = append(ts[f], nd.Threshold)
				if s.splits[f] == nil {
					s.splits[f] = map[treeRef][]float64{}
				}
				if _, ok := s.splits[f][tr]; !ok {
					s.uses[f] = append(s.uses[f], tr)
				}
				s.splits[f][tr] = append(s.splits[f][tr], nd.Threshold)
			}
		}
	}
	for f := range s.splits {
		for _, t := range s.splits[f] {
			slices.Sort(t)
		}
	}
	s.moves = make([][]cfMove, m.NumFeature)
	s.allow = make([][2]float64, m.NumFeature)
	s.unit = make([]float64, m.NumFeature)
	for f := 0; f < m.NumFeature; f++ {
		rule := s.opts.Rules[f]
		v, rg := s.x[f], m.Ranges[f]
		if rule.Fixed || v != v || len(ts[f]) == 0 || rg.Seen == 0 {
			continue
		}
		t := ts[f]
		slices.Sort(t)
		t = slices.Compact(t)
		lo, hi := rg.Lo, rg.Hi
		if rule.Min != nil {
			lo = max(lo, *rule.Min)
		}
		if rule.Max != nil {
			hi = min(hi, *rule.Max)
		}
		if lo > hi { // the rules leave no value inside the training range
			continue
		}
		scale := 1.0
		if rg.Hi > rg.Lo {
			scale = rg.Hi - rg.Lo
		}
		w := rule.Weight
		if w == 0 {
			w = 1
		}
		s.allow[f], s.unit[f] = [2]float64{lo, hi}, w/scale
		i0, _ := slices.BinarySearch(t, v) // the interval holding v: the first threshold >= v
		var mv []cfMove
		for i := 0; i <= len(t); i++ {
			a, b := math.Inf(-1), math.Inf(1)
			if i > 0 {
				a = t[i-1]
			}
			if i < len(t) {
				b = t[i]
			}
			var to float64
			switch {
			case i == i0: // the trees cannot tell; only bringing v back into range matters
				if v >= lo && v <= hi {
					continue
				}
				to = max(lo, min(v, hi))
				if !(to > a && to <= b) || (rule.Dir > 0 && to < v) || (rule.Dir < 0 && to > v) {
					continue
				}
			case i < i0: // down: the top of the interval, kept inside the allowed range
				if rule.Dir > 0 {
					continue
				}
				to = min(b, hi)
				if !(to > a && to >= lo) {
					continue
				}
			default: // up: just above the bottom
				if rule.Dir < 0 {
					continue
				}
				to = max(math.Nextafter(a, math.Inf(1)), lo)
				if !(to <= b && to <= hi) {
					continue
				}
			}
			c := w * math.Abs(to-v) / scale
			if !(c <= maxCost) {
				return fmt.Errorf("grove: feature %d: moving it from %g to %g costs %g, too large to compare; lower its weight or rescale it", f, v, to, c)
			}
			mv = append(mv, cfMove{lo: a, hi: b, to: to, cost: c})
		}
		sort.SliceStable(mv, func(i, j int) bool { return mv[i].cost < mv[j].cost })
		s.moves[f] = mv
	}
	s.xs = slices.Clone(s.x)
	s.raw = make([]float64, len(m.Base))
	return nil
}

// involved is the trees that split on any of fs, each once.
func (s *cfSearch) involved(fs ...int) []treeRef {
	if s.mark == nil {
		s.mark = make([]bool, len(s.m.Rounds)*len(s.m.Base))
	}
	var out []treeRef
	for _, f := range fs {
		for _, t := range s.uses[f] {
			if k := t.round*len(s.m.Base) + t.class; !s.mark[k] {
				s.mark[k] = true
				out = append(out, t)
			}
		}
	}
	for _, t := range out {
		s.mark[t.round*len(s.m.Base)+t.class] = false
	}
	return out
}

// baseWithout is x's raw scores less the given trees' contributions.
func (s *cfSearch) baseWithout(trees []treeRef) []float64 {
	if s.raw0 == nil {
		s.raw0 = s.m.rawScores(s.x)
	}
	base := slices.Clone(s.raw0)
	for _, t := range trees {
		base[t.class] -= s.m.Rounds[t.round][t.class].predict(s.x)
	}
	return base
}

// reaches scores s.xs with only the given trees re-evaluated, and reports
// whether it reaches the class, with the class and score.
func (s *cfSearch) reaches(base []float64, trees []treeRef) (bool, int, float64) {
	copy(s.raw, base)
	for _, t := range trees {
		s.raw[t.class] += s.m.Rounds[t.round][t.class].predict(s.xs)
	}
	return s.confirm(s.raw)
}

// confirm decides raw, scores computed in parts for s.xs, and reports whether
// they reach the class, with the class and score.
func (s *cfSearch) confirm(raw []float64) (bool, int, float64) {
	cls, score := s.m.decide(raw, s.opts.Margin)
	ok := s.goal(cls)
	// The partial sum rounds differently from a full pass. Anything that looks
	// like an answer, or is within rounding of the decision, is scored again
	// the way Predict scores it, so an answer is exactly what Predict says.
	if ok || s.close(raw) {
		cls, score = s.m.decide(s.m.rawScores(s.xs), s.opts.Margin)
		ok = s.goal(cls)
	}
	return ok, cls, score
}

func (s *cfSearch) goal(cls int) bool {
	if s.opts.Target != nil {
		return cls == *s.opts.Target
	}
	return cls != s.cur
}

// close reports raw scores within rounding of a different decision: the
// Binary score near the margin, or the top two Multiclass scores near a tie.
func (s *cfSearch) close(raw []float64) bool {
	if s.m.NumClass == 1 {
		return math.Abs(raw[0]-s.opts.Margin) <= slack(raw[0])
	}
	a, b := math.Inf(-1), math.Inf(-1)
	for _, v := range raw {
		if v > a {
			a, b = v, a
		} else if v > b {
			b = v
		}
	}
	return a-b <= slack(a)
}

// slack is far above the rounding of a sum of a few thousand leaves near v,
// and far below any difference a split makes.
func slack(v float64) float64 { return 1e-9 * (1 + math.Abs(v)) }

// accept checks the Assess status of s.xs and, if acceptable, records the
// answer, keeping the N cheapest.
func (s *cfSearch) accept(cost float64, cls int, score float64, changes []Change) bool {
	st := Determined
	if a, err := s.m.Assess(s.xs); err == nil {
		st = a.Status
	}
	if st != Determined && !s.opts.AllowUndetermined {
		return false
	}
	cf := Counterfactual{Changes: changes, Class: cls, Score: score, Cost: cost, Status: st}
	f := &s.res.Found
	i := sort.Search(len(*f), func(i int) bool { return (*f)[i].Cost > cost })
	*f = slices.Insert(*f, i, cf)
	if len(*f) > s.n {
		*f = (*f)[:s.n]
	}
	return true
}

func (s *cfSearch) change(f int, mv cfMove) Change {
	return Change{Feature: f, Name: s.m.featureName(f), From: s.x[f], To: mv.to, Lo: mv.lo, Hi: mv.hi}
}

// searchOne finds the cheapest acceptable change to f alone.
func (s *cfSearch) searchOne(f int) (float64, bool) {
	if len(s.moves[f]) == 0 {
		return 0, false
	}
	trees := s.involved(f)
	base := s.baseWithout(trees)
	defer func() { s.xs[f] = s.x[f] }()
	for _, mv := range s.moves[f] {
		if mv.cost >= s.bound() || s.over() {
			return 0, false
		}
		if !s.spend(1) {
			return 0, false
		}
		s.xs[f] = mv.to
		if ok, cls, score := s.reaches(base, trees); ok && s.accept(mv.cost, cls, score, []Change{s.change(f, mv)}) {
			return mv.cost, true
		}
	}
	return 0, false
}

// searchPair finds the cheapest acceptable change to f and g together that
// costs less than limit (the cheapest change to either alone) and the bound.
func (s *cfSearch) searchPair(f, g int, limit float64) {
	mf, mg := s.moves[f], s.moves[g]
	if len(mf) == 0 || len(mg) == 0 || mf[0].cost+mg[0].cost >= min(limit, s.bound()) {
		return
	}
	trees := s.involved(f, g)
	base := s.baseWithout(trees)
	if !s.possible(base, trees, f, g, min(limit, s.bound())) {
		return
	}
	if len(base)*(len(mf)+1)*(len(mg)+1) > maxGridCells {
		s.skip = true
		return
	}
	if !s.spend(len(mf) * len(mg)) {
		return
	}
	grid := s.grid(base, trees, f, g)
	raw := make([]float64, len(base))
	defer func() { s.xs[f], s.xs[g] = s.x[f], s.x[g] }()
	// every cell is scored already: keep those under the bound that reach the
	// class, or are within rounding of it, and confirm them cheapest first.
	// Moves are sorted by cost, so each loop stops at the first too dear.
	lim, J := min(limit, s.bound()), len(mg)
	var cand []cell
	for i := 0; i < len(mf) && mf[i].cost+mg[0].cost < lim; i++ {
		for j := 0; j < J && mf[i].cost+mg[j].cost < lim; j++ {
			for k := range raw {
				raw[k] = grid[k][i*J+j]
			}
			if s.goal(s.quickClass(raw)) || s.close(raw) {
				cand = append(cand, cell{i, j, mf[i].cost + mg[j].cost})
			}
		}
	}
	slices.SortFunc(cand, func(a, b cell) int {
		return cmp.Or(cmp.Compare(a.cost, b.cost), cmp.Compare(a.i, b.i), cmp.Compare(a.j, b.j))
	})
	for _, c := range cand {
		for k := range raw {
			raw[k] = grid[k][c.i*J+c.j]
		}
		s.xs[f], s.xs[g] = mf[c.i].to, mg[c.j].to
		if ok, cls, score := s.confirm(raw); ok &&
			s.accept(c.cost, cls, score, []Change{s.change(f, mf[c.i]), s.change(g, mg[c.j])}) {
			return
		}
	}
}

// quickClass is the class raw scores decide, without the probability.
func (s *cfSearch) quickClass(raw []float64) int {
	if s.m.NumClass == 1 {
		if raw[0] >= s.opts.Margin {
			return 1
		}
		return 0
	}
	return argmax(raw)
}

// grid scores every pair of f's and g's moves at once: grid[class][i*len(mg)+j]
// is the raw score with f at its i-th move and g at its j-th. Over the grid,
// each tree is constant on rectangles cut by its own thresholds on f and g:
// (tf+1)(tg+1) of them for tf distinct thresholds on f and tg on g, so at
// most about 4^(depth-1) for a tree of that depth, and far fewer in practice. Each tree adds its value to its rectangles in
// a difference array, in moves sorted by value, where a tree's rectangle is a
// contiguous block; one prefix sum then gives every cell. That costs a tree
// walk per rectangle plus one pass over the grid, not a walk per tree per cell.
func (s *cfSearch) grid(base []float64, trees []treeRef, f, g int) [][]float64 {
	mf, mg := s.moves[f], s.moves[g]
	pf, pg := byValue(mf), byValue(mg) // pf[r] is the move with the r-th smallest value
	I, J := len(mf), len(mg)
	size := (I + 1) * (J + 1)
	if cap(s.diff) < len(base)*size {
		s.diff = make([]float64, len(base)*size)
	}
	buf := s.diff[:len(base)*size]
	clear(buf)
	diff := make([][]float64, len(base))
	for k := range diff {
		diff[k] = buf[k*size : (k+1)*size]
	}
	add := func(k, i0, i1, j0, j1 int, v float64) { // rows [i0,i1), columns [j0,j1)
		d, w := diff[k], J+1
		d[i0*w+j0] += v
		d[i0*w+j1] -= v
		d[i1*w+j0] -= v
		d[i1*w+j1] += v
	}
	for _, t := range trees {
		tr := &s.m.Rounds[t.round][t.class]
		rf, rg := runs(s.splits[f][t], mf, pf), runs(s.splits[g][t], mg, pg)
		for _, a := range rf {
			for _, b := range rg {
				s.xs[f], s.xs[g] = mf[pf[a[0]]].to, mg[pg[b[0]]].to
				add(t.class, a[0], a[1], b[0], b[1], tr.predict(s.xs))
			}
		}
	}
	s.xs[f], s.xs[g] = s.x[f], s.x[g]
	if cap(s.cells) < len(base)*I*J {
		s.cells = make([]float64, len(base)*I*J)
	}
	out := make([][]float64, len(base))
	for k := range out {
		d, w := diff[k], J+1
		for i := 0; i <= I; i++ { // prefix sums, in place
			for j := 0; j <= J; j++ {
				if i > 0 {
					d[i*w+j] += d[(i-1)*w+j]
				}
				if j > 0 {
					d[i*w+j] += d[i*w+j-1]
				}
				if i > 0 && j > 0 {
					d[i*w+j] -= d[(i-1)*w+j-1]
				}
			}
		}
		out[k] = s.cells[k*I*J : (k+1)*I*J]
		for r := 0; r < I; r++ {
			for c := 0; c < J; c++ {
				out[k][pf[r]*J+pg[c]] = base[k] + d[r*w+c]
			}
		}
	}
	return out
}

// byValue returns the moves' indexes ordered by the value they move to.
func byValue(mv []cfMove) []int {
	p := make([]int, len(mv))
	for i := range p {
		p[i] = i
	}
	sort.Slice(p, func(a, b int) bool { return mv[p[a]].to < mv[p[b]].to })
	return p
}

// runs splits the moves, in value order p, into the stretches a tree cannot
// tell apart: values between two of its thresholds ts on the feature (sorted). Each run is a
// half-open range of positions in p.
func runs(ts []float64, mv []cfMove, p []int) [][2]int {
	var out [][2]int
	prev, k := -1, 0
	for r, i := range p {
		for k < len(ts) && ts[k] < mv[i].to { // the tree's interval: first threshold >= value; values ascend
			k++
		}
		if k != prev {
			out = append(out, [2]int{r, r + 1})
			prev = k
		} else {
			out[len(out)-1][1] = r + 1
		}
	}
	return out
}

// possible reports whether some values of f and g costing less than limit
// could reach the class: it bounds each involved tree's output over every
// leaf reachable with f and g anywhere in that budget and the other features
// as in x. It is conservative: true does not promise an answer, false rules
// one out.
func (s *cfSearch) possible(base []float64, trees []treeRef, f, g int, limit float64) bool {
	win := map[int][2]float64{f: s.window(f, limit), g: s.window(g, limit)}
	lo, hi := slices.Clone(base), slices.Clone(base)
	for _, t := range trees {
		a, b := leafRange(&s.m.Rounds[t.round][t.class], s.x, win)
		lo[t.class] += a
		hi[t.class] += b
	}
	for c := range lo { // widen by rounding, so the bound never rules out a real answer
		lo[c] -= slack(lo[c])
		hi[c] += slack(hi[c])
	}
	if s.m.NumClass == 1 { // Binary: class 1 when raw >= margin
		if s.cur == 0 {
			return hi[0] >= s.opts.Margin
		}
		return lo[0] < s.opts.Margin
	}
	canWin := func(c int) bool { // can c be the argmax? not if some other class is surely above it
		for k := range lo {
			if k != c && lo[k] > hi[c] {
				return false
			}
		}
		return true
	}
	if t := s.opts.Target; t != nil {
		return canWin(*t)
	}
	for c := range lo {
		if c != s.cur && canWin(c) {
			return true
		}
	}
	return false
}

// window is the closed range of values feature f can take for less than
// limit, its own value included (a superset: direction is ignored).
func (s *cfSearch) window(f int, limit float64) [2]float64 {
	v, a := s.x[f], s.allow[f]
	d := limit / s.unit[f]
	return [2]float64{min(v, max(a[0], v-d)), max(v, min(a[1], v+d))}
}

// leafRange is the smallest and largest leaf of t reachable from x when each
// feature in win may take any value in its window (a split whose threshold
// falls inside the window takes both branches; a value is never made missing).
func leafRange(t *tree, x []float64, win map[int][2]float64) (float64, float64) {
	lo, hi := math.Inf(1), math.Inf(-1)
	var walk func(i int)
	walk = func(i int) {
		nd := &t.Nodes[i]
		if nd.Leaf {
			lo, hi = min(lo, nd.Value), max(hi, nd.Value)
			return
		}
		if w, ok := win[nd.Feature]; ok {
			if w[0] <= nd.Threshold {
				walk(nd.Left)
			}
			if w[1] > nd.Threshold {
				walk(nd.Right)
			}
			return
		}
		v := x[nd.Feature]
		left := nd.DefaultLeft
		if v == v {
			left = v <= nd.Threshold
		}
		if left {
			walk(nd.Left)
		} else {
			walk(nd.Right)
		}
	}
	walk(0)
	return lo, hi
}

// cell is a pair of move indexes and their summed cost.
type cell struct {
	i, j int
	cost float64
}
