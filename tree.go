package grove

import (
	"errors"
	"math"
	"runtime"
	"strconv"
	"sync"
)

// node is one vertex of a regression tree. Internal nodes route on
// "feature <= threshold" (left) or otherwise (right); leaves carry a weight.
// The compact JSON tags keep serialized ensembles small.
type node struct {
	Leaf        bool    `json:"leaf,omitempty"`
	Feature     int     `json:"f,omitempty"`
	Threshold   float64 `json:"t,omitempty"`
	Left        int     `json:"l,omitempty"`
	Right       int     `json:"r,omitempty"`
	Value       float64 `json:"v,omitempty"`
	Gain        float64 `json:"g,omitempty"`  // split gain, for feature importance
	DefaultLeft bool    `json:"dl,omitempty"` // route missing (NaN) features left
	// Cover is the summed training hessian that reached the node: the weight
	// Explain uses to compute a subtree's expected value. Zero in models saved
	// before it existed.
	Cover float64 `json:"c,omitempty"`
	// MissLearned reports that training rows with this feature missing reached
	// the node, so DefaultLeft was learned from data rather than defaulted.
	// Assess treats a missing value at a node without it as unresolved.
	MissLearned bool `json:"ml,omitempty"`
}

// tree is a flat, index-linked node array. Node 0 is the root.
type tree struct {
	Nodes []node `json:"nodes"`
}

// predict routes a raw feature vector to its leaf and returns the leaf weight.
// A missing feature (NaN) follows the node's learned default direction.
func (t *tree) predict(x []float64) float64 {
	i := 0
	for !t.Nodes[i].Leaf {
		n := &t.Nodes[i]
		v := x[n.Feature]
		goLeft := n.DefaultLeft
		if v == v { // not NaN
			goLeft = v <= n.Threshold
		}
		if goLeft {
			i = n.Left
		} else {
			i = n.Right
		}
	}
	return t.Nodes[i].Value
}

// coverOf rounds a node's hessian sum to 6 significant digits for storage. It
// only weights Explain's expected values, where that precision is ample, and
// full precision would grow a saved model's JSON by roughly a further tenth.
func coverOf(h float64) float64 {
	v, _ := strconv.ParseFloat(strconv.FormatFloat(h, 'g', 6, 64), 64)
	return v
}

// treeParams are the per-tree hyperparameters the builder needs.
type treeParams struct {
	maxDepth       int
	lambda         float64
	gamma          float64
	minChildWeight float64
	lr             float64
	// mono holds a monotone constraint per feature (+1 rising, -1 falling,
	// 0 free), or nil for none; nil keeps the unconstrained arithmetic.
	mono []int
	// room is how many nodes the tree may have, or 0 for no cap.
	room int
}

// Building a node's histogram fans out across workers only when it pays: at
// least parThreshold samples (below it, goroutine overhead exceeds the work) and
// at least minParFeatures features (few features ⇒ per-worker work too small, so
// narrow fits stay fully serial and never pay the concurrency tax).
const (
	parThreshold   = 2048
	minParFeatures = 16
)

// arena pools flat per-node histogram buffers so histogram subtraction reuses
// memory across the whole forest instead of allocating per node. The histogram
// is packed feature-major with a *per-feature* offset (off[f]) and bin count
// (nb[f] = regular bins + a missing bin), so one high-cardinality feature never
// inflates the stride for the low-cardinality ones — clears and subtractions run
// over Σnb, not d·max(nb). One arena is shared across all trees of a fit; the
// recursion is single-threaded, so the free list needs no lock.
type arena struct {
	d    int
	off  []int // per-feature start index into the flat histogram
	nb   []int // per-feature bin count (regular bins + missing)
	size int   // total flat length = Σ nb
	free [][2][]float64
}

func newArena(edges [][]float64) *arena {
	d := len(edges)
	off := make([]int, d)
	nb := make([]int, d)
	total := 0
	for f, e := range edges {
		off[f] = total
		nb[f] = len(e) + 2 // regular bins (len+1) + one missing bin
		total += nb[f]
	}
	return &arena{d: d, off: off, nb: nb, size: total}
}

func (a *arena) get() (hg, hh []float64) {
	if n := len(a.free); n > 0 {
		buf := a.free[n-1]
		a.free = a.free[:n-1]
		return buf[0], buf[1]
	}
	return make([]float64, a.size), make([]float64, a.size)
}

func (a *arena) put(hg, hh []float64) { a.free = append(a.free, [2][]float64{hg, hh}) }

// builder grows one tree. A node's histogram (feature-major, packed by
// per-feature offset) is built once; on a split it builds only the smaller
// child's histogram and derives the larger by subtracting from the parent's —
// roughly halving the histogram-building work.
type builder struct {
	bt       [][]uint8
	edges    [][]float64
	g, h     []float64
	p        treeParams
	t        *tree
	ar       *arena
	nWorkers int
	// overflow is set when the root's own score overflows, which leaves every
	// gain NaN so that no split can win. Fit reports it as a failed fit.
	overflow bool
	// capped is set when the tree would pass treeParams.room; growing stops
	// there, so a cap bounds memory as the tree grows, not after it.
	capped bool
}

// buildTree's two ways to fail: the gradient sums were too large to compare
// splits (see builder.overflow), or the tree would pass treeParams.room.
var (
	errTreeOverflow = errors.New("grove: tree gradient sums overflowed")
	errNodeCap      = errors.New("grove: tree passed its node cap")
)

// buildTree grows a single regression tree over idx, taking histogram buffers
// from the shared arena. It returns errTreeOverflow or errNodeCap when the tree
// could not be built.
func buildTree(bt [][]uint8, edges [][]float64, g, h []float64, idx []int, p treeParams, ar *arena) (tree, error) {
	nWorkers := 1
	if ar.d >= minParFeatures {
		nWorkers = min(runtime.GOMAXPROCS(0), ar.d) // both at least 1 here
	}
	b := &builder{bt: bt, edges: edges, g: g, h: h, p: p, t: &tree{}, ar: ar, nWorkers: nWorkers}
	hg, hh := ar.get()
	b.buildHist(idx, hg, hh)
	b.grow(idx, 0, hg, hh, math.Inf(-1), math.Inf(1))
	switch {
	case b.capped:
		return tree{}, errNodeCap
	case b.overflow:
		return tree{}, errTreeOverflow
	}
	return *b.t, nil
}

// score is the regularized similarity term G²/(H+λ) that appears three times in
// the split gain (parent and both children). Distinct from a leaf's weight.
func score(G, H, lambda float64) float64 { return G * G / (H + lambda) }

// grow adds the subtree for idx (whose histogram is hg/hh) at the given depth,
// returns its root node index, and returns hg/hh to the arena when done with them.
// With monotone constraints, every leaf value in the subtree (before the
// learning rate) lies in [lo, hi].
func (b *builder) grow(idx []int, depth int, hg, hh []float64, lo, hi float64) int {
	if b.capped || b.p.room > 0 && len(b.t.Nodes) >= b.p.room {
		b.capped = true // the tree is discarded; unwind without growing more
		b.ar.put(hg, hh)
		return 0
	}
	// node totals: feature 0 occupies indices [0, nb[0]); every sample lands in
	// one of its bins, so summing that region is the node's (G,H).
	var G, H float64
	for i := 0; i < b.ar.nb[0]; i++ {
		G += hg[i]
		H += hh[i]
	}
	self := len(b.t.Nodes)
	b.t.Nodes = append(b.t.Nodes, node{}) // reserve; filled below

	leaf := func() int {
		// the regularized optimal weight -G/(H+λ), shrunk by the learning
		// rate; lo and hi are ±Inf without monotone constraints
		v := clamp(-G/(H+b.p.lambda), lo, hi) * b.p.lr
		b.t.Nodes[self] = node{Leaf: true, Value: v, Cover: coverOf(H)}
		b.ar.put(hg, hh)
		return self
	}
	if depth >= b.p.maxDepth || len(idx) < 2 {
		return leaf()
	}
	// A gain is the children's scores minus this one's. Once this score is
	// infinite so are the children's, the gain is Inf-Inf = NaN, and no split
	// would ever win. (A node below the root can't be the first to overflow:
	// its parent's gain would then be +Inf, which the finished model's check
	// catches.)
	if depth == 0 && math.IsInf(score(G, H, b.p.lambda), 0) {
		b.overflow = true
		return leaf()
	}

	var bestF, bestBin int
	var bestGain float64
	var defaultLeft bool
	loL, hiL, loR, hiR := lo, hi, lo, hi // the children's bounds
	if b.p.mono == nil {
		bestF, bestBin, bestGain, defaultLeft = b.bestSplit(hg, hh, G, H)
	} else {
		var wL, wR float64
		bestF, bestBin, bestGain, defaultLeft, wL, wR = b.bestSplitMono(hg, hh, G, H, lo, hi)
		// a constrained split divides the range at the midpoint of its
		// children's values, so every leaf on the lower side stays at or
		// below every leaf on the upper side. Halving a subnormal rounds, so
		// the midpoint is held between the two values.
		if bestF >= 0 && b.p.mono[bestF] != 0 {
			mid := clamp(wL/2+wR/2, min(wL, wR), max(wL, wR))
			if b.p.mono[bestF] > 0 {
				hiL, loR = mid, mid
			} else {
				loL, hiR = mid, mid
			}
		}
	}
	if bestF < 0 {
		return leaf()
	}

	// missing samples sit in the bin past bestBin, so route them by the split's
	// learned default direction — matching predict — rather than always right.
	missBin := len(b.edges[bestF]) + 1
	goesLeft := func(i int) bool {
		bin := int(b.bt[bestF][i])
		if bin == missBin {
			return defaultLeft
		}
		return bin <= bestBin
	}
	// One allocation, not two: count the split first, then fill a single
	// buffer from both ends, each side keeping its original relative order
	// (required — buildHist's accumulation is float summation, not order-
	// independent, and a seeded fit must stay bit-for-bit reproducible).
	// Count rows, not histogram mass: a histogram derived by subtraction can
	// leave float residue in an empty missing bin.
	nLeft, missLearned := 0, false
	for _, i := range idx {
		if goesLeft(i) {
			nLeft++
		}
		if int(b.bt[bestF][i]) == missBin {
			missLearned = true
		}
	}
	buf := make([]int, len(idx))
	li, ri := 0, nLeft
	for _, i := range idx {
		if goesLeft(i) {
			buf[li] = i
			li++
		} else {
			buf[ri] = i
			ri++
		}
	}
	left, right := buf[:nLeft], buf[nLeft:]

	// build only the smaller child's histogram; derive the larger by subtracting
	// it from the parent's (shg/shh hold the smaller, lhg/lhh the larger).
	shg, shh := b.ar.get()
	lhg, lhh := b.ar.get()
	rightSmaller := len(right) < len(left)
	small := left
	if rightSmaller {
		small = right
	}
	b.buildHist(small, shg, shh)
	subInto(lhg, hg, shg)
	subInto(lhh, hh, shh)
	b.ar.put(hg, hh) // parent histogram no longer needed

	// route the smaller/larger histograms to the correct left/right child.
	var lIdx, rIdx int
	if rightSmaller {
		rIdx = b.grow(right, depth+1, shg, shh, loR, hiR)
		lIdx = b.grow(left, depth+1, lhg, lhh, loL, hiL)
	} else {
		lIdx = b.grow(left, depth+1, shg, shh, loL, hiL)
		rIdx = b.grow(right, depth+1, lhg, lhh, loR, hiR)
	}
	b.t.Nodes[self] = node{
		Feature:     bestF,
		Threshold:   b.edges[bestF][bestBin],
		Left:        lIdx,
		Right:       rIdx,
		Gain:        bestGain,
		DefaultLeft: defaultLeft,
		Cover:       coverOf(H),
		MissLearned: missLearned,
	}
	return self
}

// buildHist accumulates the (gradient, hessian) histogram of idx into hg/hh
// (feature-major, packed by per-feature offset), clearing them first. Large nodes on wide
// feature sets fan out across workers, each owning a disjoint stripe of features
// — and therefore disjoint index ranges of hg/hh — so the fill is race-free.
func (b *builder) buildHist(idx []int, hg, hh []float64) {
	clear(hg)
	clear(hh)
	if b.nWorkers <= 1 || len(idx) < parThreshold {
		for f := 0; f < b.ar.d; f++ {
			b.fillFeature(f, idx, hg, hh)
		}
		return
	}
	var wg sync.WaitGroup
	chunk := (b.ar.d + b.nWorkers - 1) / b.nWorkers
	for w := 0; w < b.nWorkers; w++ {
		lo, hi := w*chunk, min((w+1)*chunk, b.ar.d)
		if lo >= hi {
			break
		}
		wg.Add(1)
		go func(lo, hi int) {
			defer wg.Done()
			for f := lo; f < hi; f++ {
				b.fillFeature(f, idx, hg, hh)
			}
		}(lo, hi)
	}
	wg.Wait()
}

func (b *builder) fillFeature(f int, idx []int, hg, hh []float64) {
	off := b.ar.off[f]
	col := b.bt[f]
	for _, i := range idx {
		bin := off + int(col[i])
		hg[bin] += b.g[i]
		hh[bin] += b.h[i]
	}
}

// subInto sets dst = a - b element-wise (the larger child's histogram).
func subInto(dst, a, b []float64) {
	for i := range dst {
		dst[i] = a[i] - b[i]
	}
}

// bestSplit scans the node's pre-built histograms for the (feature, bin)
// maximizing the regularized gain, and the direction missing values should take.
// Cheap (O(d·maxNB)) since the histograms are already built, so it stays serial;
// the cost was the fill, now parallel. G/H are the node totals (they include the
// missing bin), so for each split point it tries routing the missing mass to
// each side and keeps the better. With no missing samples both are equal, so a
// clean dataset yields the same split as if the feature had no missing bin.
func (b *builder) bestSplit(hg, hh []float64, G, H float64) (bestF, bestBin int, bestGain float64, defaultLeft bool) {
	bestF, bestBin, bestGain, defaultLeft = -1, 0, b.p.gamma, true
	try := func(f, bin int, GL, HL float64, left bool) {
		if g, ok := b.gainOf(GL, HL, G, H); ok && g > bestGain {
			bestF, bestBin, bestGain, defaultLeft = f, bin, g, left
		}
	}
	for f := 0; f < b.ar.d; f++ {
		nbReg := len(b.edges[f]) + 1 // regular bins 0..nbReg-1
		if nbReg < 2 {
			continue
		}
		off := b.ar.off[f]
		Gm, Hm := hg[off+nbReg], hh[off+nbReg] // the missing bin
		hasMissing := Gm != 0 || Hm != 0       // no missing mass ⇒ direction is irrelevant
		var GL, HL float64
		for bin := 0; bin < nbReg-1; bin++ {
			GL += hg[off+bin]
			HL += hh[off+bin]
			if !hasMissing {
				try(f, bin, GL, HL, true)
				continue
			}
			try(f, bin, GL+Gm, HL+Hm, true) // missing left: regular-left plus the missing mass
			try(f, bin, GL, HL, false)      // missing right: regular-left only
		}
	}
	return
}

// bestSplitMono is bestSplit under monotone constraints, for a node whose
// values must lie in [lo, hi]. Each child's value is clamped to that range; a
// split on a constrained feature whose clamped values go the wrong way is not
// a candidate; and the gain is the loss reduction at the clamped values. It
// also returns the best split's clamped child values (before the learning
// rate), from which grow bounds the children.
func (b *builder) bestSplitMono(hg, hh []float64, G, H, lo, hi float64) (bestF, bestBin int, bestGain float64, defaultLeft bool, wL, wR float64) {
	bestF, bestBin, bestGain, defaultLeft = -1, 0, b.p.gamma, true
	try := func(f, bin int, GL, HL float64, left bool) {
		if g, l, r, ok := b.gainMono(GL, HL, G, H, lo, hi, b.p.mono[f]); ok && g > bestGain {
			bestF, bestBin, bestGain, defaultLeft, wL, wR = f, bin, g, left, l, r
		}
	}
	for f := 0; f < b.ar.d; f++ {
		nbReg := len(b.edges[f]) + 1
		if nbReg < 2 {
			continue
		}
		off := b.ar.off[f]
		Gm, Hm := hg[off+nbReg], hh[off+nbReg]
		hasMissing := Gm != 0 || Hm != 0
		var GL, HL float64
		for bin := 0; bin < nbReg-1; bin++ {
			GL += hg[off+bin]
			HL += hh[off+bin]
			if !hasMissing {
				try(f, bin, GL, HL, true)
				continue
			}
			try(f, bin, GL+Gm, HL+Hm, true)
			try(f, bin, GL, HL, false)
		}
	}
	return
}

// gainMono is gainOf with the children's values clamped to [lo, hi]: the
// second-order loss at the parent's clamped value minus the children's at
// theirs. It is ok=false if a child is under-weight or if, for a constrained
// feature (c != 0), the clamped values go against the constraint.
func (b *builder) gainMono(GL, HL, G, H, lo, hi float64, c int) (gain, wL, wR float64, ok bool) {
	GR, HR := G-GL, H-HL
	if HL < b.p.minChildWeight || HR < b.p.minChildWeight {
		return 0, 0, 0, false
	}
	wL = clamp(-GL/(HL+b.p.lambda), lo, hi)
	wR = clamp(-GR/(HR+b.p.lambda), lo, hi)
	if c > 0 && wL > wR || c < 0 && wL < wR {
		return 0, 0, 0, false
	}
	wP := clamp(-G/(H+b.p.lambda), lo, hi)
	return b.lossAt(G, H, wP) - b.lossAt(GL, HL, wL) - b.lossAt(GR, HR, wR), wL, wR, true
}

// lossAt is the second-order loss of a node with sums G, H at value w:
// G·w + ½(H+λ)·w². At the optimum -G/(H+λ) it is -½G²/(H+λ), so gainMono
// equals gainOf when nothing is clamped.
func (b *builder) lossAt(G, H, w float64) float64 {
	return G*w + 0.5*(H+b.p.lambda)*w*w
}

// gainOf is the regularized gain of a split with the given left sums (right is
// the node total minus left), or ok=false if either child is under-weight.
func (b *builder) gainOf(GL, HL, G, H float64) (float64, bool) {
	GR, HR := G-GL, H-HL
	if HL < b.p.minChildWeight || HR < b.p.minChildWeight {
		return 0, false
	}
	return 0.5 * (score(GL, HL, b.p.lambda) + score(GR, HR, b.p.lambda) - score(G, H, b.p.lambda)), true
}
