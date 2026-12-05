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
	return fit(X, y, nil, p)
}

// FitGrouped is Fit for rows that come in groups, such as a customer's orders
// or a card's purchases: groups[i] names row i's group, in the same order as
// X. The early-stopping hold-out then takes whole groups instead of rows at
// random, so it shares no group with the rows that grow trees. It shuffles the
// groups (seeded by Seed) and holds out each one that still fits within
// ValFraction of the rows, so one large group cannot swallow the training set;
// it is an error when no group fits. It needs EarlyStop and at least two
// groups. The model records how many groups were held out
// (Provenance.ValGroups), not the ids, so refitting from the saved Params
// alone holds out rows at random.
func FitGrouped(X [][]float64, y []float64, groups []int, p Params) (*Model, error) {
	if groups == nil {
		return nil, errors.New("grove: FitGrouped needs groups")
	}
	return fit(X, y, groups, p)
}

func fit(X [][]float64, y []float64, groups []int, p Params) (*Model, error) {
	if err := p.fill(); err != nil {
		return nil, err
	}
	n := len(X)
	if n == 0 || len(y) != n {
		return nil, errors.New("grove: empty dataset or len(X) != len(y)")
	}
	d := len(X[0])
	if d == 0 {
		return nil, errors.New("grove: zero-length feature vectors")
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

	// optional train/validation split for early stopping. Val rows never enter a
	// tree and don't shape the base score; their running score is kept only to
	// measure held-out loss.
	trainIdx := iota0(n)
	var valIdx []int
	heldGroups := 0
	if p.EarlyStop > 0 && p.ValFraction > 0 && n >= 4 {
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

	var base []float64
	if p.Objective == Regression {
		base = []float64{meanIdx(y, trainIdx)} // start from the training-target mean
	} else {
		base = baseScores(y, trainIdx, k)
	}

	// raw[i] holds the running per-class score for sample i (init to base).
	raw := make([][]float64, n)
	for i := range raw {
		raw[i] = append([]float64(nil), base...)
	}

	m := &Model{
		Version:      modelVersion,
		Objective:    p.Objective,
		NumClass:     k,
		NumFeature:   d,
		Base:         base,
		LearningRate: p.LearningRate,
	}
	tp := treeParams{
		maxDepth:       p.MaxDepth,
		lambda:         p.Lambda,
		gamma:          p.Gamma,
		minChildWeight: p.MinChildWeight,
		lr:             p.LearningRate,
	}

	prob := make([]float64, k)
	perm := append([]int(nil), trainIdx...)
	nt := len(trainIdx)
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
			t := buildTree(bt, bnr.edges, g, h, sample(), tp, ar)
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
				}
			}
			for c := 0; c < k; c++ {
				t := buildTree(bt, bnr.edges, gc[c], hc[c], sample(), tp, ar)
				for i := range raw {
					raw[i][c] += t.predict(X[i])
				}
				trees[c] = t
			}
		}
		m.Rounds = append(m.Rounds, trees)

		if p.EarlyStop > 0 && len(valIdx) > 0 {
			loss := valLoss(raw, y, valIdx, k, p.Objective)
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
		return nil, errors.New("grove: the fit overflowed to a non-finite score; rescale the labels")
	}
	m.Ranges = newRanges(X, trainIdx, d)
	m.Provenance = newProvenance(X, y, len(trainIdx), p)
	m.Provenance.ValGroups = heldGroups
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
// gain squares a gradient sum, so it overflows first.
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
	return true
}

// valLoss is the mean held-out loss used for early stopping: squared error for
// Regression, log loss for classification.
func valLoss(raw [][]float64, y []float64, idx []int, k int, objective string) float64 {
	if len(idx) == 0 {
		return 0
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

// baseScores returns the initial per-class raw score (the constant model) over
// the training rows idx: the label log-odds for Binary, per-class log-frequency
// for Multiclass.
func baseScores(y []float64, idx []int, k int) []float64 {
	n := float64(len(idx))
	if k == 1 {
		var pos float64
		for _, i := range idx {
			pos += y[i]
		}
		mean := clamp(pos/n, 1e-6, 1-1e-6)
		return []float64{math.Log(mean / (1 - mean))}
	}
	cnt := make([]float64, k)
	for _, i := range idx {
		cnt[int(y[i])]++
	}
	base := make([]float64, k)
	for c := range base {
		base[c] = math.Log(clamp(cnt[c]/n, 1e-6, 1))
	}
	return base
}

// meanIdx is the mean of y over the given indices (the regression base score).
func meanIdx(y []float64, idx []int) float64 {
	if len(idx) == 0 {
		return 0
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
