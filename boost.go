package grove

import (
	"errors"
	"fmt"
	"math"
	"math/rand"
	"slices"
)

// Fit trains a gradient-boosted ensemble on X (row-major, n×d) and labels y.
// For Binary, y holds 0/1; for Multiclass, y holds class indices in [0,NumClass).
// Unset Params fields take the defaults from Default. The fit is deterministic
// for a given Seed.
func Fit(X [][]float64, y []float64, p Params) (*Model, error) {
	return fit(X, y, Options{Params: p})
}

// Options configures FitWith: the parameters, and what comes one value per
// row, in the same order as X.
type Options struct {
	Params Params
	// Groups names each row's group, as any int; the early-stopping hold-out
	// then takes whole groups (see FitGrouped). Nil holds out rows at random.
	Groups []int
	// Weights says how much each row counts in the loss: a row with weight 2
	// counts as two copies of it would. Each must be finite and not negative.
	// A row with weight 0 grows nothing: it is left out of the base score, the
	// trees and the feature ranges, though it still shapes the bin edges and
	// can be held out, where it counts for nothing. Weights are not rescaled,
	// so MinChildWeight and Lambda see their scale: weights that average about
	// 1 keep the defaults meaningful. Nil weighs every row 1.
	Weights []float64
	// Monotone constrains each feature's effect, one entry per feature: +1
	// makes the prediction (for Binary, the log-odds and so P(class 1)) never
	// fall as the feature rises (other features held), -1 never rise, 0
	// leaves it free. It holds for every value the feature can take, not only
	// those seen in training; a missing value is not ordered and follows its
	// learned direction. Binary and Regression
	// only. The model records the constraints (Model.Monotone), and Load
	// checks that every tree keeps them. Nil, or all zeros, constrains
	// nothing.
	Monotone []int
	// MaxNodes caps the tree nodes the fit may grow, all trees together, and
	// bounds its memory: about 500 bytes a node at the peak. The fit stops with
	// an error as soon as the next node would pass it, and it counts the
	// trees early stopping later drops. 0 is no cap. Not saved with the model.
	MaxNodes int
}

// FitWith is Fit with per-row options: groups for the early-stopping hold-out
// and row weights. Zero Options other than Params give the same model as
// Fit. The model records that it was weighted (Provenance.Weighted) and how
// many training rows weighed 0, not the weights, so refitting from the saved
// Params alone trains unweighted.
func FitWith(X [][]float64, y []float64, o Options) (*Model, error) {
	return fit(X, y, o)
}

// FitGrouped is Fit for rows that come in groups, such as a customer's orders
// or a card's purchases: groups[i] names row i's group, in the same order as
// X. The early-stopping hold-out then takes whole groups instead of rows at
// random, so it shares no group with the rows that grow trees. It shuffles the
// groups (seeded by Seed) and holds out each one that still fits within
// ValFraction of the rows, so one large group cannot swallow the training set;
// it is an error when no group fits. It needs EarlyStop (and so at least 4
// rows) and at least two groups. The model records how many groups were held out
// (Provenance.ValGroups), not the ids, so refitting from the saved Params
// alone holds out rows at random.
func FitGrouped(X [][]float64, y []float64, groups []int, p Params) (*Model, error) {
	if groups == nil {
		return nil, errors.New("grove: FitGrouped needs groups")
	}
	return fit(X, y, Options{Params: p, Groups: groups})
}

func fit(X [][]float64, y []float64, o Options) (*Model, error) {
	p, groups, w, mono := o.Params, o.Groups, o.Weights, o.Monotone
	if err := p.fill(); err != nil {
		return nil, err
	}
	if o.MaxNodes < 0 {
		return nil, errors.New("grove: MaxNodes must not be negative")
	}
	n := len(X)
	if n == 0 || len(y) != n {
		return nil, errors.New("grove: empty dataset or len(X) != len(y)")
	}
	d := len(X[0])
	if d == 0 {
		return nil, errors.New("grove: zero-length feature vectors")
	}
	if d > maxNumFeature {
		return nil, fmt.Errorf("grove: num_feature %d above the maximum %d", d, maxNumFeature)
	}
	for i := range X {
		if len(X[i]) != d {
			return nil, errors.New("grove: ragged feature rows")
		}
	}

	k := 1
	switch p.Objective {
	case Multiclass:
		k = p.NumClass
		for _, yi := range y {
			if !classIndex(yi, k) {
				return nil, fmt.Errorf("grove: label %g is not a class index in [0,%d)", yi, k)
			}
		}
	case Binary:
		for _, yi := range y {
			if yi != 0 && yi != 1 {
				return nil, errors.New("grove: binary labels must be 0 or 1")
			}
		}
	case Regression:
		for _, yi := range y {
			if math.IsNaN(yi) || math.IsInf(yi, 0) {
				return nil, errors.New("grove: regression labels must be finite")
			}
		}
	}

	if mono != nil {
		if p.Objective == Multiclass {
			return nil, errors.New("grove: monotone constraints need Binary or Regression")
		}
		if len(mono) != d {
			return nil, fmt.Errorf("grove: monotone constraints: %d given for %d features", len(mono), d)
		}
		for f, c := range mono {
			if c < -1 || c > 1 {
				return nil, fmt.Errorf("grove: monotone constraint %d is %d; use 1, -1 or 0", f, c)
			}
		}
		if !slices.ContainsFunc(mono, func(c int) bool { return c != 0 }) {
			mono = nil // all free: the unconstrained fit, bit for bit
		} else {
			mono = slices.Clone(mono)
		}
	}

	bnr := fitBinner(X, p.MaxBins)
	bt := bnr.transpose(X)

	if groups != nil {
		if len(groups) != n {
			return nil, fmt.Errorf("grove: %d groups for %d rows", len(groups), n)
		}
		if p.EarlyStop <= 0 {
			return nil, errors.New("grove: groups need EarlyStop")
		}
		if !slices.ContainsFunc(groups, func(g int) bool { return g != groups[0] }) {
			return nil, errors.New("grove: groups need at least two distinct groups")
		}
	}
	if w != nil {
		if len(w) != n {
			return nil, fmt.Errorf("grove: %d weights for %d rows", len(w), n)
		}
		for i, wi := range w {
			if !(wi >= 0) || math.IsInf(wi, 1) { // !(>=) catches NaN
				return nil, fmt.Errorf("grove: weight %d is %g; weights must be finite and not negative", i, wi)
			}
		}
		// over every row, so no part of them (training or hold-out) can overflow
		if sumIdx(w, iota0(n)) > math.MaxFloat64 {
			return nil, errors.New("grove: the weights sum past the float64 range; rescale them")
		}
	}
	overflowed := errors.New("grove: the fit overflowed to a non-finite score; rescale the labels")
	if w != nil {
		overflowed = errors.New("grove: the fit reached a non-finite score; rescale the labels or the weights (sums past about 1e150, or weights so small a hessian underflows, do this)")
	}

	// optional train/validation split for early stopping. Val rows never enter a
	// tree and don't shape the base score; their running score is kept only to
	// measure held-out loss.
	trainIdx := iota0(n)
	var valIdx []int
	heldGroups := 0
	if p.EarlyStop > 0 {
		if n < 4 {
			return nil, errors.New("grove: EarlyStop needs at least 4 rows to hold some out")
		}
		sr := rand.New(rand.NewSource(p.Seed ^ 0x9e3779b9))
		nv := clamp(int(p.ValFraction*float64(n)), 1, n-1)
		if groups != nil {
			var err error
			if valIdx, trainIdx, heldGroups, err = groupHoldout(groups, nv, sr); err != nil {
				return nil, err
			}
		} else {
			sr.Shuffle(n, func(i, j int) { trainIdx[i], trainIdx[j] = trainIdx[j], trainIdx[i] })
			valIdx, trainIdx = trainIdx[:nv], trainIdx[nv:]
		}
	}
	// a row with weight 0 grows nothing; growIdx is the training rows that do
	growIdx := trainIdx
	if w != nil {
		growIdx = slices.DeleteFunc(slices.Clone(trainIdx), func(i int) bool { return w[i] == 0 })
		if len(growIdx) == 0 {
			return nil, errors.New("grove: every training row has weight 0")
		}
		if len(valIdx) > 0 && sumIdx(w, valIdx) == 0 {
			return nil, errors.New("grove: every row in the early-stopping hold-out has weight 0; the hold-out is drawn by Seed without regard to the weights, so change Seed or ValFraction, or give more rows weight")
		}
	}

	var base []float64
	if p.Objective == Regression {
		base = []float64{meanIdx(y, growIdx, w)} // start from the training-target mean
	} else {
		base = baseScores(y, growIdx, k, w)
	}

	// raw[i] holds the running per-class score for sample i (init to base).
	raw := make([][]float64, n)
	for i := range raw {
		raw[i] = append([]float64(nil), base...)
	}

	m := &Model{
		Version:      baseVersion,
		Objective:    p.Objective,
		NumClass:     k,
		NumFeature:   d,
		Base:         base,
		LearningRate: p.LearningRate,
		Monotone:     mono,
	}
	if mono != nil {
		m.Version = modelVersion // a field older grove drops; see modelVersion
	}
	tp := treeParams{
		maxDepth:       p.MaxDepth,
		lambda:         p.Lambda,
		gamma:          p.Gamma,
		minChildWeight: p.MinChildWeight,
		lr:             p.LearningRate,
		mono:           mono,
	}

	prob := make([]float64, k)
	perm := append([]int(nil), growIdx...)
	nt := len(growIdx)
	ks := nt
	if p.Subsample < 1 {
		if ks = int(p.Subsample * float64(nt)); ks < 1 {
			ks = 1
		}
	}
	rng := rand.New(rand.NewSource(p.Seed))
	sample := func() []int {
		if p.Subsample >= 1 {
			return perm
		}
		return partialSample(perm, ks, rng)
	}

	// gradient/hessian scratch: one pair for binary; per-class arrays for
	// multiclass, so a round computes softmax once per sample (O(n·k)) rather
	// than once per (sample, class) (O(n·k²)).
	g := make([]float64, n)
	h := make([]float64, n)
	var gc, hc [][]float64
	if k > 1 {
		gc = make([][]float64, k)
		hc = make([][]float64, k)
		for c := range gc {
			gc[c] = make([]float64, n)
			hc[c] = make([]float64, n)
		}
	}

	ar := newArena(bnr.edges) // node-histogram buffer pool, shared across all trees

	// build grows one tree, within what is left of MaxNodes.
	nodes := 0
	build := func(g, h []float64, idx []int) (tree, error) {
		if o.MaxNodes > 0 {
			if tp.room = o.MaxNodes - nodes; tp.room <= 0 {
				return tree{}, errNodeCap
			}
		}
		t, err := buildTree(bt, bnr.edges, g, h, idx, tp, ar)
		nodes += len(t.Nodes)
		return t, err
	}
	// failed is the fit's error for a tree build's.
	failed := func(err error) error {
		if err == errNodeCap {
			return fmt.Errorf("grove: the fit would pass MaxNodes, %d tree nodes; lower Rounds or MaxDepth, or raise MinChildWeight or Gamma", o.MaxNodes)
		}
		return overflowed
	}

	bestRound, bestLoss, since := -1, math.Inf(1), 0
	for round := 0; round < p.Rounds; round++ {
		trees := make([]tree, k)
		if k == 1 {
			if p.Objective == Regression {
				for i := range raw {
					g[i], h[i] = raw[i][0]-y[i], 1 // squared error: g=pred−y, h=1
				}
			} else {
				for i := range raw {
					g[i], h[i] = gradHess(sigmoid(raw[i][0]), y[i])
				}
			}
			if w != nil {
				for i := range g {
					g[i] *= w[i]
					h[i] *= w[i]
				}
			}
			t, err := build(g, h, sample())
			if err != nil {
				return nil, failed(err)
			}
			for i := range raw {
				raw[i][0] += t.predict(X[i])
			}
			trees[0] = t
		} else {
			for i := range raw {
				softmax(raw[i], prob)
				yi := int(y[i])
				for c := 0; c < k; c++ {
					yc := 0.0
					if yi == c {
						yc = 1
					}
					gc[c][i], hc[c][i] = gradHess(prob[c], yc)
					if w != nil {
						gc[c][i] *= w[i]
						hc[c][i] *= w[i]
					}
				}
			}
			for c := 0; c < k; c++ {
				t, err := build(gc[c], hc[c], sample())
				if err != nil {
					return nil, failed(err)
				}
				for i := range raw {
					raw[i][c] += t.predict(X[i])
				}
				trees[c] = t
			}
		}
		m.Rounds = append(m.Rounds, trees)

		if p.EarlyStop > 0 && len(valIdx) > 0 {
			loss := valLoss(raw, y, valIdx, k, p.Objective, w)
			if math.IsNaN(loss) || math.IsInf(loss, 0) {
				return nil, overflowed // early stopping cannot compare it
			}
			if loss < bestLoss-1e-12 {
				bestLoss, bestRound, since = loss, round, 0
			} else if since++; since >= p.EarlyStop {
				break
			}
		}
	}
	// early stopping keeps only the trees up to the best validation round.
	if p.EarlyStop > 0 && bestRound >= 0 && bestRound+1 < len(m.Rounds) {
		m.Rounds = m.Rounds[:bestRound+1]
	}
	if !m.finite() {
		// finite labels or weights whose sums overflow: a split's gain squares
		// a gradient sum, so it goes first, past about 1e154
		return nil, overflowed
	}
	m.Ranges = newRanges(X, growIdx, d)
	m.Provenance = newProvenance(X, y, len(growIdx), p)
	m.Provenance.ValGroups = heldGroups
	if w != nil {
		m.Provenance.Weighted = true
		m.Version = modelVersion
		m.Provenance.ZeroWeightRows = len(trainIdx) - len(growIdx)
	}
	return m, nil
}

// groupHoldout splits rows by group for early stopping: it shuffles the
// distinct groups and holds out each, in that order, that keeps the hold-out
// within nv rows, stopping when it has exactly nv. Since nv is at most half the
// rows, at least one group always trains. Both index lists are in row order.
func groupHoldout(groups []int, nv int, r *rand.Rand) (val, train []int, held int, err error) {
	size := map[int]int{}
	var ids []int // distinct groups, in order of first appearance
	for _, g := range groups {
		if size[g] == 0 {
			ids = append(ids, g)
		}
		size[g]++
	}
	r.Shuffle(len(ids), func(i, j int) { ids[i], ids[j] = ids[j], ids[i] })
	out := map[int]bool{}
	rows := 0
	for _, g := range ids {
		if rows == nv {
			break
		}
		if rows+size[g] <= nv {
			out[g] = true
			rows += size[g]
			held++
		}
	}
	if held == 0 {
		return nil, nil, 0, fmt.Errorf("grove: every group has more than the %d rows the early-stopping hold-out may take; raise ValFraction or use smaller groups", nv)
	}
	for i, g := range groups {
		if out[g] {
			val = append(val, i)
		} else {
			train = append(train, i)
		}
	}
	return val, train, held, nil
}

// finite reports whether every number the model saves is finite: the base
// scores, leaf values, and each split's threshold, gain and cover. A split's
// gain squares a gradient sum, so it overflows first. It also reports whether
// each feature's importance, the sum of its gains, is finite, as Load needs.
func (m *Model) finite() bool {
	ok := func(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }
	for _, b := range m.Base {
		if !ok(b) {
			return false
		}
	}
	for _, round := range m.Rounds {
		for _, t := range round {
			for _, n := range t.Nodes {
				if !ok(n.Cover) || n.Leaf && !ok(n.Value) || !n.Leaf && (!ok(n.Threshold) || !ok(n.Gain)) {
					return false
				}
			}
		}
	}
	return m.importanceOverflow() < 0
}

// valLoss is the mean held-out loss used for early stopping: squared error for
// Regression, log loss for classification. With weights it is the weighted
// mean.
func valLoss(raw [][]float64, y []float64, idx []int, k int, objective string, w []float64) float64 {
	if len(idx) == 0 {
		return 0
	}
	if w != nil {
		return weightedValLoss(raw, y, idx, k, objective, w)
	}
	var s float64
	switch {
	case objective == Regression:
		for _, i := range idx {
			d := raw[i][0] - y[i]
			s += d * d
		}
	case k == 1:
		for _, i := range idx {
			p := clamp(sigmoid(raw[i][0]), 1e-15, 1-1e-15)
			if y[i] == 1 {
				s -= math.Log(p)
			} else {
				s -= math.Log(1 - p)
			}
		}
	default:
		prob := make([]float64, k)
		for _, i := range idx {
			softmax(raw[i], prob)
			s -= math.Log(clamp(prob[int(y[i])], 1e-15, 1))
		}
	}
	return s / float64(len(idx))
}

// weightedValLoss is valLoss's weighted mean, kept apart so the unweighted
// path keeps its exact arithmetic (and every unweighted model its bits).
func weightedValLoss(raw [][]float64, y []float64, idx []int, k int, objective string, w []float64) float64 {
	var s, sw float64
	prob := make([]float64, k)
	for _, i := range idx {
		var l float64
		switch {
		case objective == Regression:
			d := raw[i][0] - y[i]
			l = d * d
		case k == 1:
			p := clamp(sigmoid(raw[i][0]), 1e-15, 1-1e-15)
			if y[i] == 1 {
				l = -math.Log(p)
			} else {
				l = -math.Log(1 - p)
			}
		default:
			softmax(raw[i], prob)
			l = -math.Log(clamp(prob[int(y[i])], 1e-15, 1))
		}
		s += w[i] * l
		sw += w[i]
	}
	return s / sw
}

// sumIdx is the sum of w over the given indices.
func sumIdx(w []float64, idx []int) float64 {
	var s float64
	for _, i := range idx {
		s += w[i]
	}
	return s
}

// baseScores returns the initial per-class raw score (the constant model) over
// the training rows idx: the label log-odds for Binary, per-class log-frequency
// for Multiclass; with weights (w not nil), each row counted w[i] times.
func baseScores(y []float64, idx []int, k int, w []float64) []float64 {
	n := float64(len(idx))
	if w != nil {
		n = sumIdx(w, idx)
	}
	wt := func(i int) float64 {
		if w == nil {
			return 1
		}
		return w[i]
	}
	if k == 1 {
		var pos float64
		for _, i := range idx {
			pos += wt(i) * y[i]
		}
		mean := clamp(pos/n, 1e-6, 1-1e-6)
		return []float64{math.Log(mean / (1 - mean))}
	}
	cnt := make([]float64, k)
	for _, i := range idx {
		cnt[int(y[i])] += wt(i)
	}
	base := make([]float64, k)
	for c := range base {
		base[c] = math.Log(clamp(cnt[c]/n, 1e-6, 1))
	}
	return base
}

// meanIdx is the mean of y over the given indices (the regression base
// score), weighted when w is not nil.
func meanIdx(y []float64, idx []int, w []float64) float64 {
	if len(idx) == 0 {
		return 0
	}
	if w != nil {
		var s float64
		for _, i := range idx {
			s += w[i] * y[i]
		}
		return s / sumIdx(w, idx)
	}
	var s float64
	for _, i := range idx {
		s += y[i]
	}
	return s / float64(len(idx))
}

// gradHess is the shared GBDT derivative shape for a probability p and 0/1
// target: gradient p−target, hessian p(1−p) floored to keep splits finite.
func gradHess(p, target float64) (g, h float64) {
	const eps = 1e-6
	return p - target, math.Max(p*(1-p), eps)
}
