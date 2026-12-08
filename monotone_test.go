package grove

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"math/rand"
	"slices"
	"strings"
	"testing"
)

// wavyData's label rises and falls with x0 (a sine) and falls with x1, so an
// unconstrained fit is not monotone in x0; x2 is noise and some x0 are missing.
func wavyData(n int, objective string, seed int64) (X [][]float64, y []float64) {
	r := rand.New(rand.NewSource(seed))
	for range n {
		x := []float64{r.Float64() * 10, r.Float64() * 10, r.NormFloat64()}
		z := 1.5*math.Sin(x[0]) + 0.3*x[0] - 0.4*x[1] + 0.5*r.NormFloat64()
		if r.Float64() < 0.05 {
			x[0] = math.NaN()
		}
		if objective == Regression {
			y = append(y, z)
		} else {
			y = append(y, map[bool]float64{true: 1}[z > 0])
		}
		X = append(X, x)
	}
	return X, y
}

// raw is the model's score before the link: what the constraint is on.
func raw(m *Model, x []float64) float64 { return m.rawScores(x)[0] }

// violation scans feature f of each row over every value that changes the
// score (each split threshold on f, and just above it) and far beyond the
// training range, and returns a description of the first place the score
// moves against direction c, or "".
func violation(m *Model, X [][]float64, f, c int) string {
	vals := []float64{-1e300, 1e300}
	for _, round := range m.Rounds {
		for _, n := range round[0].Nodes {
			if !n.Leaf && n.Feature == f {
				vals = append(vals, n.Threshold, math.Nextafter(n.Threshold, math.Inf(1)))
			}
		}
	}
	slices.Sort(vals)
	for _, row := range X {
		x := slices.Clone(row)
		prev := math.NaN()
		for _, v := range vals {
			x[f] = v
			s := raw(m, x)
			if prev == prev && (c > 0 && s < prev || c < 0 && s > prev) {
				return fmt.Sprintf("row %v: the score moves from %g to %g at %g", row, prev, s, v)
			}
			prev = s
		}
	}
	return ""
}

// The constrained fit is monotone in every constrained feature, for every
// row and every value, across objectives, weights, groups, early stopping,
// subsampling, depth and no L2; the unconstrained fit on the same data is not.
func TestMonotoneHolds(t *testing.T) {
	for _, obj := range []string{Binary, Regression} {
		X, y := wavyData(800, obj, 1)
		free, err := Fit(X, y, Params{Objective: obj, Rounds: 60, MaxDepth: 4})
		if err != nil {
			t.Fatal(err)
		}
		if violation(free, X[:40], 0, 1) == "" {
			t.Fatalf("%s: the unconstrained fit is already monotone in x0; the data does not test the constraint", obj)
		}
		w := make([]float64, len(X))
		g := make([]int, len(X))
		for i := range w {
			w[i], g[i] = float64(i%3), i/10
		}
		for _, c := range []struct {
			name string
			o    Options
		}{
			{"plain", Options{}},
			{"deep, no L2", Options{Params: Params{MaxDepth: 8, Lambda: -1}}},
			{"weights", Options{Weights: w}},
			{"subsample and early stopping on groups", Options{Params: Params{Subsample: 0.6, EarlyStop: 10, Rounds: 300}, Groups: g}},
		} {
			o := c.o
			o.Params.Objective = obj
			if o.Params.Rounds == 0 {
				o.Params.Rounds = 60
			}
			if o.Params.MaxDepth == 0 {
				o.Params.MaxDepth = 4
			}
			o.Monotone = []int{1, -1, 0}
			m, err := FitWith(X, y, o)
			if err != nil {
				t.Fatalf("%s %s: %v", obj, c.name, err)
			}
			if v := violation(m, X[:60], 0, 1); v != "" {
				t.Errorf("%s %s: x0 rising: %s", obj, c.name, v)
			}
			if v := violation(m, X[:60], 1, -1); v != "" {
				t.Errorf("%s %s: x1 falling: %s", obj, c.name, v)
			}
			if !slices.Equal(m.Monotone, []int{1, -1, 0}) {
				t.Errorf("%s %s: model records %v", obj, c.name, m.Monotone)
			}
			if err := monotoneTree(m.Rounds[0][0], m.Monotone); err != nil {
				t.Errorf("%s %s: %v", obj, c.name, err)
			}
			var buf bytes.Buffer
			if err := m.Save(&buf); err != nil {
				t.Fatal(err)
			}
			if _, err := Load(&buf); err != nil {
				t.Errorf("%s %s: Load refused its own model: %v", obj, c.name, err)
			}
		}
	}
}

// Where the truth is monotone, the constraint costs little: the constrained
// fit's held-out loss is close to the unconstrained one's, and well below the
// constant model's.
func TestMonotoneStillLearns(t *testing.T) {
	r := rand.New(rand.NewSource(2))
	var X [][]float64
	var y []float64
	for range 3000 {
		x := []float64{r.Float64() * 10, r.Float64() * 10}
		X = append(X, x)
		y = append(y, map[bool]float64{true: 1}[0.6*x[0]-0.5*x[1]+r.NormFloat64() > 0.5])
	}
	p := Params{Objective: Binary, Rounds: 80, MaxDepth: 3}
	free, _ := Fit(X[:2000], y[:2000], p)
	mono, err := FitWith(X[:2000], y[:2000], Options{Params: p, Monotone: []int{1, -1}})
	if err != nil {
		t.Fatal(err)
	}
	loss := func(m *Model) float64 {
		var s float64
		for i := 2000; i < 3000; i++ {
			q := clamp(m.Predict(X[i])[0], 1e-15, 1-1e-15)
			if y[i] == 1 {
				s -= math.Log(q)
			} else {
				s -= math.Log(1 - q)
			}
		}
		return s / 1000
	}
	lf, lm, l0 := loss(free), loss(mono), math.Log(2)
	t.Logf("held-out log loss: free %.4f, monotone %.4f", lf, lm)
	if lm > lf*1.05 || lm > l0/2 {
		t.Errorf("monotone %.4f against free %.4f (constant %.4f): the constraint should cost little here", lm, lf, l0)
	}
}

// No constraint, or all zeros, is the unconstrained fit, bit for bit.
func TestMonotoneAllFree(t *testing.T) {
	X, y := wavyData(300, Binary, 3)
	p := Params{Objective: Binary, Rounds: 30, MaxDepth: 4}
	a, _ := Fit(X, y, p)
	b, err := FitWith(X, y, Options{Params: p, Monotone: []int{0, 0, 0}})
	if err != nil {
		t.Fatal(err)
	}
	if sa, sb := mustSum(t, a), mustSum(t, b); sa != sb || b.Monotone != nil {
		t.Errorf("all zeros: hash %s against %s, recorded %v", sb, sa, b.Monotone)
	}
	var buf bytes.Buffer
	if err := a.Save(&buf); err != nil {
		t.Fatal(err)
	}
	if strings.Contains(buf.String(), `"monotone"`) {
		t.Error("an unconstrained model saved a monotone field")
	}
}

// gainMono is gainOf when nothing is clamped and no constraint applies.
func TestGainMonoMatchesGainOf(t *testing.T) {
	r := rand.New(rand.NewSource(4))
	b := &builder{p: treeParams{lambda: 1, minChildWeight: 1, lr: 0.1}}
	for range 1000 {
		// float64() rounds each input once: the spec lets the compiler fuse
		// an unconverted a+b*c differently at each place it is used
		G, H := float64(r.NormFloat64()*50), float64(5+r.Float64()*100)
		GL, HL := float64(r.NormFloat64()*25), float64(1+r.Float64()*(H-2))
		want, ok1 := b.gainOf(GL, HL, G, H)
		got, wL, wR, ok2 := b.gainMono(GL, HL, G, H, math.Inf(-1), math.Inf(1), 0)
		if ok1 != ok2 || math.Abs(got-want) > 1e-9*math.Max(1, math.Abs(want)) {
			t.Fatalf("G %g H %g GL %g HL %g: gainMono %g (%v), gainOf %g (%v)", G, H, GL, HL, got, ok2, want, ok1)
		}
		if wL != -GL/(HL+1) || wR != -(G-GL)/(H-HL+1) {
			t.Fatalf("child values %g %g", wL, wR)
		}
	}
	// left sums -10/5 and right 10/15 give values 10/6 and -10/16: falling,
	// so +1 refuses the split and -1 takes it
	inf := math.Inf(1)
	if _, _, _, ok := b.gainMono(-10, 5, 0, 20, -inf, inf, 1); ok {
		t.Error("+1 took a split whose left value is above its right")
	}
	if _, wL, wR, ok := b.gainMono(-10, 5, 0, 20, -inf, inf, -1); !ok || wL != 10.0/6 || wR != -10.0/16 {
		t.Errorf("-1: ok %v, values %g %g", ok, wL, wR)
	}
	// mirrored, left 10/5 and right -10/15 rise: -1 refuses, +1 takes it
	if _, _, _, ok := b.gainMono(10, 5, 0, 20, -inf, inf, -1); ok {
		t.Error("-1 took a split whose left value is below its right")
	}
	if _, _, _, ok := b.gainMono(10, 5, 0, 20, -inf, inf, 1); !ok {
		t.Error("+1 refused a rising split")
	}
	// clamping holds the values inside the node's range, and the gain is the
	// loss reduction at the clamped values
	g, wL, wR, ok := b.gainMono(-10, 5, 0, 20, -0.5, 0.5, 0)
	if want := b.lossAt(0, 20, 0) - b.lossAt(-10, 5, 0.5) - b.lossAt(10, 15, -0.5); !ok || wL != 0.5 || wR != -0.5 || g != want {
		t.Errorf("clamped: ok %v, values %g %g, gain %g want %g", ok, wL, wR, g, want)
	}
	// the parent's own value is clamped too: G -30 wants 30/21, held at 0.5
	g, _, _, _ = b.gainMono(-10, 5, -30, 20, -0.5, 0.5, 0)
	if want := b.lossAt(-30, 20, 0.5) - b.lossAt(-10, 5, 0.5) - b.lossAt(-20, 15, 0.5); g != want {
		t.Errorf("clamped parent: gain %g, want %g", g, want)
	}
}

// Subnormal values: half of 5e-324 rounds to 0, so the midpoint of two equal
// child values can leave the range between them. A split with no gain would
// take such children, and Fit no longer takes one (it refuses a negative
// Gamma), so this grows the trees directly with a negative Gamma to keep the
// builder's own guard under test.
func TestMonotoneSubnormal(t *testing.T) {
	s := math.SmallestNonzeroFloat64
	splits := 0
	defer func() {
		if splits == 0 {
			t.Error("no tree split, so nothing was checked")
		}
	}()
	for seed := int64(0); seed < 200; seed++ {
		r := rand.New(rand.NewSource(seed))
		n := 40 + r.Intn(60)
		var X [][]float64
		var y []float64
		for range n {
			x := float64(r.Intn(12))
			X = append(X, []float64{x, float64(r.Intn(3))})
			y = append(y, (math.Floor(x/3)+float64(r.Intn(3))-1)*s*float64(1+r.Intn(3)))
		}
		bnr := fitBinner(X, 255)
		bt := bnr.transpose(X)
		for _, c := range []int{1, -1} {
			mono := []int{c, 0}
			tp := treeParams{maxDepth: 6, gamma: -1, minChildWeight: 1e-300, lr: 1, mono: mono}
			m := &Model{Version: modelVersion, Objective: Regression, NumClass: 1, NumFeature: 2,
				Base: []float64{meanIdx(y, iota0(n), nil)}, LearningRate: 1, Monotone: mono}
			m.Ranges = newRanges(X, iota0(n), 2)
			m.Provenance = newProvenance(X, y, n, Params{Objective: Regression})
			g, h := make([]float64, n), make([]float64, n)
			ar := newArena(bnr.edges)
			cur := make([]float64, n)
			for i := range cur {
				cur[i] = m.Base[0]
			}
			for range 10 {
				for i := range g {
					g[i], h[i] = cur[i]-y[i], 1
				}
				tr, err := buildTree(bt, bnr.edges, g, h, iota0(n), tp, ar)
				if err != nil {
					t.Fatalf("seed %d, %+d: overflow", seed, c)
				}
				for i := range cur {
					cur[i] += tr.predict(X[i])
				}
				splits += len(tr.Nodes) - 1
				m.Rounds = append(m.Rounds, []tree{tr})
			}
			if v := violation(m, X, 0, c); v != "" {
				t.Fatalf("seed %d, %+d: %s", seed, c, v)
			}
			if err := m.Save(io.Discard); err != nil {
				t.Fatalf("seed %d, %+d: %v", seed, c, err)
			}
			for _, rd := range m.Rounds {
				if err := monotoneTree(rd[0], m.Monotone); err != nil {
					t.Fatalf("seed %d, %+d: %v", seed, c, err)
				}
			}
		}
	}
}

func TestMonotoneErrors(t *testing.T) {
	X, y := wavyData(50, Binary, 5)
	for name, c := range map[string]struct {
		p    Params
		mono []int
		want string
	}{
		"short":      {Params{}, []int{1, 0}, "monotone constraints: 2 given for 3 features"},
		"long":       {Params{}, []int{1, 0, 0, 0}, "monotone constraints: 4 given for 3 features"},
		"two":        {Params{}, []int{2, 0, 0}, "monotone constraint 0 is 2"},
		"multiclass": {Params{Objective: Multiclass, NumClass: 2}, []int{1, 0, 0}, "need Binary or Regression"},
	} {
		if _, err := FitWith(X, y, Options{Params: c.p, Monotone: c.mono}); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: error %v, want %q", name, err, c.want)
		}
	}
}

// Load refuses a model whose trees break its recorded constraints, or whose
// constraints are malformed, before it looks at the hash.
func TestLoadChecksMonotone(t *testing.T) {
	X, y := wavyData(400, Binary, 6)
	m, err := FitWith(X, y, Options{Params: Params{Objective: Binary, Rounds: 10, MaxDepth: 3}, Monotone: []int{1, 0, 0}})
	if err != nil {
		t.Fatal(err)
	}
	// find a split on x0 and swap its subtrees' values: raise every leaf on
	// the left above every leaf on the right
	broken := *m
	broken.Rounds = [][]tree{{{Nodes: slices.Clone(m.Rounds[0][0].Nodes)}}}
	nodes := broken.Rounds[0][0].Nodes
	split := slices.IndexFunc(nodes, func(n node) bool { return !n.Leaf && n.Feature == 0 })
	if split < 0 {
		t.Fatal("no split on x0 in the first tree")
	}
	var mark func(i int, v float64)
	mark = func(i int, v float64) {
		if nodes[i].Leaf {
			nodes[i].Value = v
			return
		}
		mark(nodes[i].Left, v)
		mark(nodes[i].Right, v)
	}
	mark(nodes[split].Left, 1)
	mark(nodes[split].Right, -1)
	for name, c := range map[string]struct {
		m    Model
		want string
	}{
		"tree against it": {broken, "against its monotone constraint +1"},
		"short":           {withMono(*m, []int{1}), "monotone has 1 entries, want num_feature 3"},
		"value":           {withMono(*m, []int{1, 0, -2}), "monotone constraint 2 is -2"},
		"multiclass": {func() Model {
			c := *m
			c.Objective, c.NumClass, c.Base, c.Rounds = Multiclass, 2, []float64{0, 0}, nil
			return c
		}(), "a multiclass model with monotone constraints"},
	} {
		b, err := json.Marshal(&c.m)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := Load(bytes.NewReader(b)); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: Load error %v, want %q", name, err, c.want)
		}
	}
	// one leaf out of order is enough: a split on x0 whose left side holds
	// -5 and +5 and whose right side holds 0 breaks +1 (5 > 0), though its
	// smallest values are in order; mirrored, it breaks -1
	hand := func(c, l1, l2, r float64) Model {
		return Model{Version: 1, Objective: Binary, NumClass: 1, NumFeature: 2, Base: []float64{0}, LearningRate: 0.1,
			Monotone: []int{int(c), 0}, Rounds: [][]tree{{{Nodes: []node{
				{Feature: 0, Threshold: 5, Left: 1, Right: 4},
				{Feature: 1, Threshold: 5, Left: 2, Right: 3},
				{Leaf: true, Value: l1}, {Leaf: true, Value: l2}, {Leaf: true, Value: r},
			}}}}}
	}
	for name, c := range map[string]struct {
		m  Model
		ok bool
	}{
		"+1, one left leaf above the right": {hand(1, -5, 5, 0), false},
		"+1, in order":                      {hand(1, -5, -1, 0), true},
		"-1, one left leaf below the right": {hand(-1, 5, -5, 0), false},
		"-1, in order":                      {hand(-1, 5, 1, 0), true},
	} {
		b, _ := json.Marshal(&c.m)
		if _, err := Load(bytes.NewReader(b)); (err == nil) != c.ok {
			t.Errorf("%s: Load error %v", name, err)
		}
	}
	// the same broken trees without a recorded constraint load fine
	free := broken
	free.Monotone = nil
	b, _ := json.Marshal(&free)
	if _, err := Load(bytes.NewReader(b)); err != nil {
		t.Errorf("unconstrained: %v", err)
	}
}

func withMono(m Model, mono []int) Model {
	m.Monotone = mono
	return m
}

// sigmoid never falls between adjacent floats, so a rising raw score is a
// rising probability: the e^x/(1+e^x) form fell by an ulp at x below.
func TestSigmoidMonotone(t *testing.T) {
	for _, start := range []float64{-0.7586407880165513 - 1e-10, -1, -5, -30, 0, 3} {
		x, p := start, sigmoid(start)
		for range 200000 {
			nx := math.Nextafter(x, math.Inf(1))
			if np := sigmoid(nx); np < p {
				t.Fatalf("sigmoid(%v) = %v, then sigmoid(%v) = %v", x, p, nx, np)
			} else {
				x, p = nx, np
			}
		}
	}
	if sigmoid(-800) != 0 || sigmoid(800) != 1 || sigmoid(0) != 0.5 {
		t.Errorf("tails: %v %v %v", sigmoid(-800), sigmoid(800), sigmoid(0))
	}
}

// A model with monotone constraints or row weights is written as version 2,
// which grove 0.5.0 and earlier refuse as too new instead of dropping the
// fields; a plain one stays version 1; a version-1 file with the fields
// (from grove 0.5.0) still loads, and its constraints are still checked.
func TestVersionTwoFields(t *testing.T) {
	X, y := wavyData(200, Binary, 3)
	w := make([]float64, len(X))
	for i := range w {
		w[i] = 1
	}
	p := Params{Objective: Binary, Rounds: 10, MaxDepth: 3}
	for _, c := range []struct {
		name string
		o    Options
		want int
	}{
		{"plain", Options{Params: p}, 1},
		{"weighted", Options{Params: p, Weights: w}, 2},
		{"monotone", Options{Params: p, Monotone: []int{1, 0, 0}}, 2},
		{"all-free", Options{Params: p, Monotone: []int{0, 0, 0}}, 1},
	} {
		m, err := FitWith(X, y, c.o)
		if err != nil {
			t.Fatal(err)
		}
		if m.Version != c.want {
			t.Errorf("%s: version %d, want %d", c.name, m.Version, c.want)
		}
	}
	m, err := FitWith(X, y, Options{Params: p, Monotone: []int{1, 0, 0}})
	if err != nil {
		t.Fatal(err)
	}
	m.Version = 1 // as grove 0.5.0 wrote it
	var buf bytes.Buffer
	if err := m.Save(&buf); err != nil {
		t.Fatal(err)
	}
	back, err := Load(&buf)
	if err != nil || !slices.Equal(back.Monotone, []int{1, 0, 0}) {
		t.Fatalf("version-1 file with monotone: %v, %v", err, back)
	}
	m.Version = 3
	buf.Reset()
	if err := m.Save(&buf); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(&buf); err == nil || !strings.Contains(err.Error(), "model version 3 newer than supported 2") {
		t.Errorf("version 3: %v", err)
	}
}
