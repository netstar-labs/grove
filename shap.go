package grove

import (
	"fmt"
	"math"
	"sort"
)

// SHAP attributes class's raw score for x to the features with Shapley
// values: each feature gets its average marginal effect over every order in
// which the features could be revealed, where "feature unknown" means
// averaging over the tree's branches in proportion to their training cover
// (path-dependent TreeSHAP, Lundberg et al. 2018). The contributions add up
// to Raw - Bias, like Explain's, and Bias is the same; unlike Explain's, a
// feature's credit does not depend on how deep the trees split on it, and two
// features that matter equally get equal credit. It costs about depth^2 times
// a tree's leaves per tree, against Explain's one path. Use class 0 for
// Binary and Regression. A missing value is a known value that follows the
// split's default direction, as in Predict. It returns ErrNoCover for a model
// with a node that has no cover, an error for a tree deeper than 100,000 levels
// (only a crafted file has one), and ErrNonFinite when the result is not
// finite.
func (m *Model) SHAP(x []float64, class int) (*Explanation, error) {
	if len(x) < m.NumFeature {
		return nil, fmt.Errorf("grove: vector has %d features, model needs %d", len(x), m.NumFeature)
	}
	if class < 0 || class >= m.NumClass {
		return nil, fmt.Errorf("grove: class %d out of range [0,%d)", class, m.NumClass)
	}
	if err := m.checkDepth(class); err != nil {
		return nil, err
	}
	phi := make([]float64, m.NumFeature)
	e := &Explanation{Class: class, Bias: m.Base[class]}
	for _, round := range m.Rounds {
		t := &round[class]
		ev, err := expected(t) // also checks every split has covers
		if err != nil {
			return nil, err
		}
		e.Bias += ev[0]
		s := shapTree{t: t, x: x, phi: phi}
		s.recurse(0, nil, 1, 1, -1)
	}
	e.Raw = m.rawScores(x)[class]
	for f, d := range phi {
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

// shapTree runs Algorithm 2 of Lundberg, Erion and Lee, "Consistent
// individualized feature attribution for tree ensembles" (2018), on one tree.
// The path holds, for each distinct feature split on above the current node,
// the share of cover that follows the path when the feature is unknown (z)
// and whether x follows it when known (o, 0 or 1), and w, the weights of the
// subsets of those features by size, from which a leaf's Shapley weights are
// read off.
type shapTree struct {
	t   *tree
	x   []float64
	phi []float64
}

type shapStep struct {
	d    int     // feature, -1 for the root's placeholder
	z, o float64 // fraction of cover on the path with the feature unknown; 1 if x goes this way, else 0
	w    float64 // permutation weight
}

func (s *shapTree) recurse(j int, path []shapStep, pz, po float64, pi int) {
	path = extend(path, pz, po, pi)
	n := &s.t.Nodes[j]
	if n.Leaf {
		for i := 1; i < len(path); i++ {
			w := unwoundSum(path, i)
			s.phi[path[i].d] += w * (path[i].o - path[i].z) * n.Value
		}
		return
	}
	hot, cold := n.Right, n.Left
	if v := s.x[n.Feature]; (v == v && v <= n.Threshold) || (v != v && n.DefaultLeft) {
		hot, cold = n.Left, n.Right
	}
	iz, io := 1.0, 1.0
	for k := 1; k < len(path); k++ { // a feature already on the path: take it off, carry its fractions down
		if path[k].d == n.Feature {
			iz, io = path[k].z, path[k].o
			path = unwind(path, k)
			break
		}
	}
	cover := s.t.Nodes[n.Left].Cover + s.t.Nodes[n.Right].Cover
	s.recurse(hot, path, iz*s.t.Nodes[hot].Cover/cover, io, n.Feature)
	s.recurse(cold, path, iz*s.t.Nodes[cold].Cover/cover, 0, n.Feature)
}

// extend returns a copy of path with one more feature, updating the subset
// weights: each subset either leaves the new feature unknown (z) or knows it
// (o).
func extend(path []shapStep, pz, po float64, pi int) []shapStep {
	l := len(path)
	out := make([]shapStep, l+1, l+2)
	copy(out, path)
	out[l] = shapStep{d: pi, z: pz, o: po}
	if l == 0 {
		out[l].w = 1
	}
	for i := l - 1; i >= 0; i-- {
		out[i+1].w += po * out[i].w * float64(i+1) / float64(l+1)
		out[i].w = pz * out[i].w * float64(l-i) / float64(l+1)
	}
	return out
}

// unwind returns a copy of path without step i, undoing its extend.
func unwind(path []shapStep, i int) []shapStep {
	l := len(path) - 1
	out := make([]shapStep, l+1)
	copy(out, path)
	nw := out[l].w
	z, o := out[i].z, out[i].o
	for j := l - 1; j >= 0; j-- {
		if o != 0 {
			t := out[j].w
			out[j].w = nw * float64(l+1) / (float64(j+1) * o)
			nw = t - out[j].w*z*float64(l-j)/float64(l+1)
		} else {
			out[j].w = out[j].w * float64(l+1) / (z * float64(l-j))
		}
	}
	for j := i; j < l; j++ {
		out[j].d, out[j].z, out[j].o = out[j+1].d, out[j+1].z, out[j+1].o
	}
	return out[:l]
}

// unwoundSum is the total weight of path with step i unwound, without
// building the unwound path.
func unwoundSum(path []shapStep, i int) float64 {
	l := len(path) - 1
	z, o := path[i].z, path[i].o
	nw := path[l].w
	total := 0.0
	for j := l - 1; j >= 0; j-- {
		if o != 0 {
			t := nw * float64(l+1) / (float64(j+1) * o)
			total += t
			nw = path[j].w - t*z*float64(l-j)/float64(l+1)
		} else {
			total += path[j].w * float64(l+1) / (z * float64(l-j))
		}
	}
	return total
}
