package grove

import (
	"bytes"
	"encoding/json"
	"math"
	"math/rand"
	"strings"
	"testing"
)

// condExp is a tree's expected output given only the features in known
// (bit f set): at a split on a known feature follow x, as Predict does; at any
// other split average the two children by training cover. It is the value
// function path-dependent TreeSHAP takes Shapley values of, written from its
// definition and sharing no code with shap.go.
func condExp(t *tree, x []float64, known uint, j int) float64 {
	n := &t.Nodes[j]
	if n.Leaf {
		return n.Value
	}
	if known&(1<<uint(n.Feature)) != 0 {
		v := x[n.Feature]
		if (v == v && v <= n.Threshold) || (v != v && n.DefaultLeft) {
			return condExp(t, x, known, n.Left)
		}
		return condExp(t, x, known, n.Right)
	}
	cl, cr := t.Nodes[n.Left].Cover, t.Nodes[n.Right].Cover
	return (cl*condExp(t, x, known, n.Left) + cr*condExp(t, x, known, n.Right)) / (cl + cr)
}

// bruteSHAP is the Shapley value of every feature by enumerating all 2^d
// subsets: phi_i = sum over S without i of |S|!(d-|S|-1)!/d! (v(S+i) - v(S)),
// v summed over the class's trees.
func bruteSHAP(m *Model, x []float64, class int) (phi []float64, bias float64) {
	d := m.NumFeature
	v := make([]float64, 1<<uint(d))
	for s := range v {
		for _, round := range m.Rounds {
			v[s] += condExp(&round[class], x, uint(s), 0)
		}
	}
	fact := make([]float64, d+1)
	fact[0] = 1
	for i := 1; i <= d; i++ {
		fact[i] = fact[i-1] * float64(i)
	}
	phi = make([]float64, d)
	for i := 0; i < d; i++ {
		for s := 0; s < len(v); s++ {
			if s&(1<<uint(i)) != 0 {
				continue
			}
			k := 0
			for b := s; b != 0; b &= b - 1 {
				k++
			}
			phi[i] += fact[k] * fact[d-k-1] / fact[d] * (v[s|1<<uint(i)] - v[s])
		}
	}
	return phi, m.Base[class] + v[0]
}

func checkSHAP(t *testing.T, tag string, m *Model, x []float64, class int) *Explanation {
	t.Helper()
	e, err := m.SHAP(x, class)
	if err != nil {
		t.Fatalf("%s: %v", tag, err)
	}
	want, bias := bruteSHAP(m, x, class)
	got := make([]float64, m.NumFeature)
	sum := e.Bias
	for _, c := range e.Contribs {
		got[c.Feature] = c.Delta
		sum += c.Delta
		if c.Name != m.featureName(c.Feature) || !(c.Value == x[c.Feature] || (c.Value != c.Value && x[c.Feature] != x[c.Feature])) {
			t.Fatalf("%s: contribution %+v for x %v", tag, c, x)
		}
	}
	tol := func(a float64) float64 { return 1e-9 * (1 + math.Abs(a)) }
	for f := range want {
		if math.Abs(got[f]-want[f]) > tol(want[f]) {
			t.Fatalf("%s: feature %d: SHAP %v, brute force %v\n got %v\nwant %v", tag, f, got[f], want[f], got, want)
		}
	}
	if math.Abs(e.Bias-bias) > tol(bias) || math.Abs(sum-e.Raw) > tol(e.Raw) || e.Raw != m.rawScores(x)[class] {
		t.Fatalf("%s: bias %v (brute %v), bias+sum %v, raw %v", tag, e.Bias, bias, sum, e.Raw)
	}
	for i := 1; i < len(e.Contribs); i++ {
		if math.Abs(e.Contribs[i].Delta) > math.Abs(e.Contribs[i-1].Delta) {
			t.Fatalf("%s: contributions not largest first: %+v", tag, e.Contribs)
		}
	}
	return e
}

// SHAP equals the Shapley values of the cover-weighted conditional
// expectation, computed by brute force over all subsets, on every objective
// and class, with missing values, values outside the range, and deep trees
// that split on one feature several times along a path.
func TestSHAPMatchesBruteForce(t *testing.T) {
	rng := rand.New(rand.NewSource(3))
	for _, c := range []struct {
		name string
		p    Params
		k    int
	}{
		{"binary", Params{Objective: Binary, Rounds: 15, MaxDepth: 4}, 2},
		{"deep", Params{Objective: Binary, Rounds: 6, MaxDepth: 8, MinChildWeight: 0.1}, 2},
		{"multiclass", Params{Objective: Multiclass, NumClass: 3, Rounds: 8, MaxDepth: 4}, 3},
		{"regression", Params{Objective: Regression, Rounds: 12, MaxDepth: 5}, 0},
	} {
		X, y := cfData(1500, 9, max(c.k, 2))
		if c.k == 0 {
			for i, x := range X {
				y[i] = 3*x[0] - 2*x[1]*x[2] + rng.NormFloat64()*0.1
				if x[1] != x[1] {
					y[i] = 3 * x[0]
				}
			}
		}
		m, err := Fit(X, y, c.p)
		if err != nil {
			t.Fatal(err)
		}
		repeats := 0 // paths that split on a feature twice: the unwind case
		for _, round := range m.Rounds {
			for _, tr := range round {
				repeats += pathRepeats(&tr, 0, map[int]int{})
			}
		}
		if repeats == 0 {
			t.Errorf("%s fixture: no path splits on a feature twice", c.name)
		}
		probe, _ := cfData(40, 10, 2)
		probe = append(probe, []float64{2, -1, 0.5, 0.5, 0.5, 0.5}, []float64{math.NaN(), math.NaN(), 0.5, 0.5, 0.5, 0.5})
		for i, x := range probe {
			if i%5 == 0 {
				x[rng.Intn(6)] = math.NaN()
			}
			for class := 0; class < m.NumClass; class++ {
				checkSHAP(t, c.name, m, x, class)
			}
		}
	}
}

// pathRepeats counts leaves whose path splits on some feature more than once.
func pathRepeats(t *tree, j int, seen map[int]int) int {
	n := &t.Nodes[j]
	if n.Leaf {
		for _, c := range seen {
			if c > 1 {
				return 1
			}
		}
		return 0
	}
	seen[n.Feature]++
	r := pathRepeats(t, n.Left, seen) + pathRepeats(t, n.Right, seen)
	seen[n.Feature]--
	return r
}

// One tree worked out by hand. f0 at the root (cover 10: 6 left, 4 right),
// f1 under the left child (cover 6: 3 and 3). Leaves: f0 left & f1 left 1,
// f0 left & f1 right 3, f0 right 10. For x = (left, right): v({}) = .6*2 +
// .4*10 = 5.2, v({0}) = 2, v({1}) = .6*3 + .4*10 = 5.8, v({0,1}) = 3.
// phi0 = ((2-5.2) + (3-5.8))/2 = -3, phi1 = ((5.8-5.2) + (3-2))/2 = 0.8.
// Saabas gives f0 2-5.2 = -3.2 and f1 3-2 = 1: the root feature takes more.
func TestSHAPByHand(t *testing.T) {
	m := &Model{Objective: Regression, NumClass: 1, NumFeature: 2, Base: []float64{0}, Rounds: [][]tree{{{Nodes: []node{
		{Feature: 0, Threshold: 0.5, Left: 1, Right: 2, Cover: 10},
		{Feature: 1, Threshold: 0.5, Left: 3, Right: 4, Cover: 6},
		{Leaf: true, Value: 10, Cover: 4},
		{Leaf: true, Value: 1, Cover: 3},
		{Leaf: true, Value: 3, Cover: 3},
	}}}}}
	x := []float64{0.2, 0.9}
	e, err := m.SHAP(x, 0)
	if err != nil {
		t.Fatal(err)
	}
	got := map[int]float64{}
	for _, c := range e.Contribs {
		got[c.Feature] = c.Delta
	}
	near := func(a, b float64) bool { return math.Abs(a-b) < 1e-12 }
	if !near(e.Bias, 5.2) || !near(got[0], -3) || !near(got[1], 0.8) || e.Raw != 3 {
		t.Errorf("SHAP bias %v contribs %v raw %v; want 5.2, {0:-3, 1:0.8}, 3", e.Bias, got, e.Raw)
	}
	s, _ := m.Explain(x, 0)
	sg := map[int]float64{}
	for _, c := range s.Contribs {
		sg[c.Feature] = c.Delta
	}
	if !near(sg[0], -3.2) || !near(sg[1], 1) {
		t.Errorf("Saabas %v; want {0:-3.2, 1:1}", sg)
	}
}

func TestSHAPErrors(t *testing.T) {
	X, y := cfData(300, 1, 2)
	m, _ := Fit(X, y, Params{Objective: Binary, Rounds: 3, MaxDepth: 2})
	if _, err := m.SHAP(X[0][:2], 0); err == nil {
		t.Error("short row accepted")
	}
	if _, err := m.SHAP(X[0], 1); err == nil {
		t.Error("class 1 of a binary model accepted")
	}
	old := *m
	old.Rounds = [][]tree{{{Nodes: append([]node(nil), m.Rounds[0][0].Nodes...)}}}
	for i := range old.Rounds[0][0].Nodes {
		old.Rounds[0][0].Nodes[i].Cover = 0
	}
	if _, err := old.SHAP(X[0], 0); err != ErrNoCover {
		t.Errorf("model without covers: %v, want ErrNoCover", err)
	}
}

// A model whose nodes share a child is not a tree, and Load refuses it: SHAP
// and the counterfactual bound walk both branches of a split, and on a chain
// of shared children that is 2^depth paths.
func TestLoadRefusesSharedChildren(t *testing.T) {
	leaf := node{Leaf: true, Value: 1, Cover: 1}
	for name, nodes := range map[string][]node{
		"left == right": {{Feature: 0, Threshold: 0.5, Left: 1, Right: 1, Cover: 2}, leaf},
		"two parents": {
			{Feature: 0, Threshold: 0.5, Left: 1, Right: 2, Cover: 3},
			{Feature: 0, Threshold: 0.2, Left: 3, Right: 4, Cover: 2},
			{Feature: 0, Threshold: 0.8, Left: 3, Right: 5, Cover: 1}, // 3 again
			leaf, leaf, leaf,
		},
	} {
		m := &Model{Version: modelVersion, Objective: Regression, NumClass: 1, NumFeature: 1, Base: []float64{0}, Rounds: [][]tree{{{Nodes: nodes}}}}
		b, err := json.Marshal(m)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := Load(bytes.NewReader(b)); err == nil || !strings.Contains(err.Error(), "not a tree") {
			t.Errorf("%s: Load error %v, want not a tree", name, err)
		}
	}
}
