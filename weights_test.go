package grove

import (
	"bytes"
	"encoding/json"
	"math"
	"math/rand"
	"slices"
	"strings"
	"testing"
)

// gridData has features on a small integer grid, so the bin edges are the
// midpoints between the values present and do not move when rows are copied
// or dropped. The label depends on x0 and x1; x2 is noise.
func gridData(n int, objective string, seed int64) (X [][]float64, y []float64) {
	r := rand.New(rand.NewSource(seed))
	for range n {
		x := []float64{float64(r.Intn(12)), float64(r.Intn(12)), float64(r.Intn(5))}
		z := 0.5*x[0] - 0.4*x[1] + r.NormFloat64()
		switch objective {
		case Regression:
			y = append(y, z)
		case Multiclass:
			y = append(y, float64(clamp(int(z/2)+2, 0, 2)))
		default:
			y = append(y, map[bool]float64{true: 1}[z > 0])
		}
		X = append(X, x)
	}
	return X, y
}

func paramsFor(objective string) Params {
	p := Params{Objective: objective, Rounds: 30, MaxDepth: 3}
	if objective == Multiclass {
		p.NumClass = 3
	}
	return p
}

// treesJSON is what a fit learned (base, trees and ranges), without the
// provenance, which records the data and so differs between the fits compared.
func treesJSON(t *testing.T, m *Model) string {
	t.Helper()
	b, err := json.Marshal(struct {
		Base   []float64
		Rounds [][]tree
		Ranges []Range
	}{m.Base, m.Rounds, m.Ranges})
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

var objectives = []string{Binary, Multiclass, Regression}

// Fit and FitGrouped are FitWith with nothing else set: the same model, bit for bit.
func TestFitWithMatchesFit(t *testing.T) {
	X, y, g := groupedData(60, 10, 11)
	for _, p := range []Params{
		{Objective: Binary, Rounds: 40},
		{Objective: Binary, Rounds: 200, EarlyStop: 10, Subsample: 0.7, Seed: 4},
		{Objective: Regression, Rounds: 40, EarlyStop: 5},
		{Objective: Multiclass, NumClass: 2, Rounds: 20},
	} {
		a, err := Fit(X, y, p)
		if err != nil {
			t.Fatal(err)
		}
		b, _ := FitWith(X, y, Options{Params: p})
		if sa, sb := mustSum(t, a), mustSum(t, b); sa != sb {
			t.Errorf("%+v: Fit %s, FitWith %s", p, sa, sb)
		}
		if p.EarlyStop > 0 {
			a, _ := FitGrouped(X, y, g, p)
			b, _ := FitWith(X, y, Options{Params: p, Groups: g})
			if sa, sb := mustSum(t, a), mustSum(t, b); sa != sb {
				t.Errorf("%+v: FitGrouped %s, FitWith %s", p, sa, sb)
			}
		}
	}
}

func mustSum(t *testing.T, m *Model) string {
	t.Helper()
	s, err := m.Sum()
	if err != nil {
		t.Fatal(err)
	}
	return s
}

// Weighing every row 1 learns what no weights learn; only the provenance says
// the fit was weighted.
func TestWeightsAllOne(t *testing.T) {
	for _, obj := range objectives {
		X, y := gridData(400, obj, 1)
		for _, es := range []int{0, 5} {
			p := paramsFor(obj)
			p.EarlyStop = es
			plain, err := Fit(X, y, p)
			if err != nil {
				t.Fatal(err)
			}
			ones := make([]float64, len(X))
			for i := range ones {
				ones[i] = 1
			}
			w, err := FitWith(X, y, Options{Params: p, Weights: ones})
			if err != nil {
				t.Fatal(err)
			}
			if plain.TreeCount() != w.TreeCount() {
				t.Fatalf("%s es %d: %d trees unweighted, %d weighed 1", obj, es, plain.TreeCount(), w.TreeCount())
			}
			for _, x := range X[:50] {
				if a, b := plain.Predict(x), w.Predict(x); !closeAll(a, b, 1e-12) {
					t.Fatalf("%s es %d: %v unweighted, %v weighed 1", obj, es, a, b)
				}
			}
			if !w.Provenance.Weighted || plain.Provenance.Weighted || w.Provenance.ZeroWeightRows != 0 {
				t.Errorf("%s: provenance weighted %v / %v", obj, plain.Provenance.Weighted, w.Provenance.Weighted)
			}
		}
	}
}

func closeAll(a, b []float64, tol float64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if math.Abs(a[i]-b[i]) > tol {
			return false
		}
	}
	return true
}

// A row of weight k learns what k copies of it learn: the same gradient and
// hessian sums, up to the order of float addition.
func TestWeightsAsCopies(t *testing.T) {
	for _, obj := range objectives {
		X, y := gridData(300, obj, 2)
		r := rand.New(rand.NewSource(3))
		w := make([]float64, len(X))
		var Xc [][]float64
		var yc []float64
		for i := range X {
			w[i] = float64(1 + r.Intn(3))
			for range int(w[i]) {
				Xc = append(Xc, X[i])
				yc = append(yc, y[i])
			}
		}
		p := paramsFor(obj)
		weighted, err := FitWith(X, y, Options{Params: p, Weights: w})
		if err != nil {
			t.Fatal(err)
		}
		copies, err := Fit(Xc, yc, p)
		if err != nil {
			t.Fatal(err)
		}
		for i, x := range X {
			if a, b := weighted.Predict(x), copies.Predict(x); !closeAll(a, b, 1e-9) {
				t.Fatalf("%s row %d: weighted %v, copies %v", obj, i, a, b)
			}
		}
		// the base score is the weighted one, exactly as the copies give it
		if !closeAll(weighted.Base, copies.Base, 1e-12) {
			t.Errorf("%s: base %v weighted, %v copies", obj, weighted.Base, copies.Base)
		}
	}
}

// A row of weight 0 learns what leaving it out learns, bit for bit, when the
// bin edges are the same; and it is left out of the ranges and TrainRows.
func TestZeroWeightIsLeftOut(t *testing.T) {
	for _, obj := range objectives {
		X, y := gridData(300, obj, 4)
		w := make([]float64, len(X))
		var Xk [][]float64
		var yk []float64
		for i := range X {
			if i%4 != 0 {
				w[i] = 1
				Xk = append(Xk, X[i])
				yk = append(yk, y[i])
			}
		}
		p := paramsFor(obj)
		p.Subsample = 0.7 // the sample is drawn from the rows that grow trees
		zero, err := FitWith(X, y, Options{Params: p, Weights: w})
		if err != nil {
			t.Fatal(err)
		}
		kept, err := Fit(Xk, yk, p)
		if err != nil {
			t.Fatal(err)
		}
		if a, b := treesJSON(t, zero), treesJSON(t, kept); a != b {
			t.Errorf("%s: weight 0 learned differently from leaving the rows out", obj)
		}
		pv := zero.Provenance
		if pv.Rows != 300 || pv.TrainRows != 225 || pv.ZeroWeightRows != 75 || !pv.Weighted {
			t.Errorf("%s: provenance rows %d, train %d, zero %d, weighted %v; want 300, 225, 75, true",
				obj, pv.Rows, pv.TrainRows, pv.ZeroWeightRows, pv.Weighted)
		}
	}
}

// A value seen only in a zero-weight row is outside what the model learned.
func TestZeroWeightRangeIsUnseen(t *testing.T) {
	X, y := gridData(200, Binary, 5)
	w := make([]float64, len(X))
	for i := range w {
		w[i] = 1
	}
	X[7] = []float64{40, 3, 1}
	w[7] = 0
	m, err := FitWith(X, y, Options{Params: paramsFor(Binary), Weights: w})
	if err != nil {
		t.Fatal(err)
	}
	if r := m.Ranges[0]; r.Hi != 11 || r.Seen != 199 {
		t.Errorf("x0 range hi %g over %d rows; want 11 over 199 (the weight-0 row's 40 left out)", r.Hi, r.Seen)
	}
}

// Rows of weight 0 still shape the bin edges: every split threshold is an edge
// of all the rows, and here those differ from the edges of the weighted rows.
func TestZeroWeightShapesBins(t *testing.T) {
	X, y := gridData(400, Binary, 5)
	w := make([]float64, len(X))
	var kept [][]float64
	for i := range X {
		w[i] = 1
		if i%2 == 0 { // weigh 0, with x0 between the grid's values
			X[i] = []float64{float64(i%11) + 0.5, X[i][1], X[i][2]}
			w[i] = 0
		} else {
			kept = append(kept, X[i])
		}
	}
	p := paramsFor(Binary)
	p.MaxBins = 6
	m, err := FitWith(X, y, Options{Params: p, Weights: w})
	if err != nil {
		t.Fatal(err)
	}
	all, some := fitBinner(X, 6).edges[0], fitBinner(kept, 6).edges[0]
	if slices.Equal(all, some) {
		t.Fatalf("x0 edges %v either way; the test needs them to differ", all)
	}
	splits := 0
	for _, round := range m.Rounds {
		for _, tr := range round {
			for _, n := range tr.Nodes {
				if !n.Leaf && n.Feature == 0 {
					splits++
					if !slices.Contains(all, n.Threshold) {
						t.Errorf("x0 split at %g; edges of all rows %v, of the weighted rows %v", n.Threshold, all, some)
					}
				}
			}
		}
	}
	if splits == 0 {
		t.Fatal("no split on x0")
	}
}

// With early stopping, rows of weight 0 can be held out and count for nothing
// there, and the hold-out's loss is the weighted mean.
func TestWeightedHoldout(t *testing.T) {
	X, y := gridData(400, Binary, 6)
	p := paramsFor(Binary)
	p.Rounds, p.EarlyStop, p.ValFraction = 300, 10, 0.25
	w := make([]float64, len(X))
	for i := range w {
		w[i] = 1
		if i%5 == 0 {
			w[i] = 0
		}
	}
	m, err := FitWith(X, y, Options{Params: p, Weights: w})
	if err != nil {
		t.Fatal(err)
	}
	pv := m.Provenance
	if pv.Rows-pv.TrainRows-pv.ZeroWeightRows != 100 {
		t.Errorf("rows %d, train %d, zero %d: want a hold-out of 100", pv.Rows, pv.TrainRows, pv.ZeroWeightRows)
	}
	// the weighted mean, by hand: rows weighing 3 and 1, losses log 2 and 2 log 2
	raw := [][]float64{{0}, {math.Log(1.0 / 3)}}
	yy := []float64{1, 1} // P = 0.5 and 0.25
	got := valLoss(raw, yy, []int{0, 1}, 1, Binary, []float64{3, 1})
	if want := (3*math.Log(2) + 2*math.Log(2)) / 4; math.Abs(got-want) > 1e-12 {
		t.Errorf("weighted log loss %v, want %v", got, want)
	}
	got = valLoss([][]float64{{1}, {4}}, []float64{0, 0}, []int{0, 1}, 1, Regression, []float64{1, 3})
	if want := (1 + 3*16.0) / 4; got != want {
		t.Errorf("weighted squared error %v, want %v", got, want)
	}
	prob := [][]float64{{0, 0}, {0, math.Log(3)}} // P(class 1) = 0.5 and 0.75
	got = valLoss(prob, []float64{1, 1}, []int{0, 1}, 2, Multiclass, []float64{1, 1})
	if want := (math.Log(2) - math.Log(0.75)) / 2; math.Abs(got-want) > 1e-12 {
		t.Errorf("weighted multiclass loss %v, want %v", got, want)
	}
}

// Early stopping reads the weighted hold-out loss: hold-out rows with flipped
// labels stop the fit early at weight 1 and are ignored at weight 0. The
// training rows weigh 1 in both fits, so only the stopping round can differ.
func TestWeightedHoldoutStops(t *testing.T) {
	X, y := gridData(400, Binary, 6)
	p := paramsFor(Binary)
	p.Rounds, p.EarlyStop, p.ValFraction = 300, 10, 0.25
	bad := slices.Clone(y)
	ones := make([]float64, len(X))
	for i := range ones {
		ones[i] = 1
	}
	ignore := slices.Clone(ones)
	for j, i := range holdoutRows(len(X), p) {
		if j%2 == 0 {
			bad[i] = 1 - bad[i]
			ignore[i] = 0
		}
	}
	counted, err := FitWith(X, bad, Options{Params: p, Weights: ones})
	if err != nil {
		t.Fatal(err)
	}
	ignored, err := FitWith(X, bad, Options{Params: p, Weights: ignore})
	if err != nil {
		t.Fatal(err)
	}
	if a, b := counted.TreeCount(), ignored.TreeCount(); a >= b {
		t.Errorf("%d trees with the flipped hold-out rows weighing 1, %d with them weighing 0; want fewer", a, b)
	}
	t.Logf("trees: %d counted, %d ignored", counted.TreeCount(), ignored.TreeCount())
}

// Groups and weights together: the hold-out is whole groups, drawn as
// without weights; weighing every row 1 changes nothing; and rows of weight 0
// in the training groups are counted apart from the hold-out.
func TestWeightsWithGroups(t *testing.T) {
	X, y, g := groupedData(60, 10, 11)
	p := Params{Objective: Binary, Rounds: 200, EarlyStop: 10, Seed: 4}
	plain, err := FitGrouped(X, y, g, p)
	if err != nil {
		t.Fatal(err)
	}
	ones := make([]float64, len(X))
	for i := range ones {
		ones[i] = 1
	}
	same, err := FitWith(X, y, Options{Params: p, Groups: g, Weights: ones})
	if err != nil {
		t.Fatal(err)
	}
	if a, b := treesJSON(t, plain), treesJSON(t, same); a != b {
		t.Error("grouped, weighing every row 1 learned differently from no weights")
	}
	w := slices.Clone(ones)
	for i := range w {
		if i%3 == 0 {
			w[i] = 0
		}
	}
	m, err := FitWith(X, y, Options{Params: p, Groups: g, Weights: w})
	if err != nil {
		t.Fatal(err)
	}
	pv, pp := m.Provenance, plain.Provenance
	if pv.ValGroups != pp.ValGroups || pv.Rows-pv.TrainRows-pv.ZeroWeightRows != pp.Rows-pp.TrainRows {
		t.Errorf("weighted: %d groups, hold-out %d rows; unweighted: %d groups, %d rows",
			pv.ValGroups, pv.Rows-pv.TrainRows-pv.ZeroWeightRows, pp.ValGroups, pp.Rows-pp.TrainRows)
	}
	if pv.ZeroWeightRows == 0 || pv.ZeroWeightRows >= 200 {
		t.Errorf("%d training rows weigh 0; a third of the training rows should", pv.ZeroWeightRows)
	}
}

// Weights on the positives move the base score to the weighted log-odds.
func TestWeightedBase(t *testing.T) {
	X, y := gridData(500, Binary, 7)
	w := make([]float64, len(X))
	var pos, neg float64
	for i := range w {
		w[i] = 1 + 4*y[i]
		pos += w[i] * y[i]
		neg += w[i] * (1 - y[i])
	}
	m, err := FitWith(X, y, Options{Params: paramsFor(Binary), Weights: w})
	if err != nil {
		t.Fatal(err)
	}
	if want := math.Log(pos / neg); math.Abs(m.Base[0]-want) > 1e-12 {
		t.Errorf("base %v, want log(%g/%g) = %v", m.Base[0], pos, neg, want)
	}
	yr := make([]float64, len(X))
	var s, sw float64
	for i := range yr {
		yr[i] = float64(i % 7)
		s += w[i] * yr[i]
		sw += w[i]
	}
	r, err := FitWith(X, yr, Options{Params: paramsFor(Regression), Weights: w})
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(r.Base[0]-s/sw) > 1e-12 {
		t.Errorf("regression base %v, want the weighted mean %v", r.Base[0], s/sw)
	}
}

func TestWeightErrors(t *testing.T) {
	X, y := gridData(40, Binary, 8)
	ones := func(f func(w []float64)) []float64 {
		w := make([]float64, len(X))
		for i := range w {
			w[i] = 1
		}
		f(w)
		return w
	}
	es := Params{Objective: Binary, EarlyStop: 5, ValFraction: 0.25}
	held := holdoutRows(len(X), es)
	heldWeigh := func(v float64) []float64 {
		return ones(func(w []float64) {
			for _, i := range held {
				w[i] = v
			}
		})
	}
	yr := make([]float64, len(X)) // regression labels 0 and 100: residuals near 50
	for i := range yr {
		yr[i] = 100 * y[i]
	}
	esr := Params{Objective: Regression, EarlyStop: 5, ValFraction: 0.25}
	for name, c := range map[string]struct {
		w    []float64
		p    Params
		want string
	}{
		"short":         {make([]float64, 39), Params{}, "39 weights for 40 rows"},
		"empty":         {[]float64{}, Params{}, "0 weights for 40 rows"},
		"long":          {make([]float64, 41), Params{}, "41 weights for 40 rows"},
		"negative":      {ones(func(w []float64) { w[3] = -1 }), Params{}, "weight 3 is -1"},
		"NaN":           {ones(func(w []float64) { w[5] = math.NaN() }), Params{}, "weight 5 is NaN"},
		"+Inf":          {ones(func(w []float64) { w[6] = math.Inf(1) }), Params{}, "weight 6 is +Inf"},
		"all zero":      {make([]float64, 40), Params{}, "every training row has weight 0"},
		"sum overflows": {ones(func(w []float64) { w[0], w[1] = math.MaxFloat64, math.MaxFloat64 }), Params{}, "sum past the float64 range"},
		"hold-out zero": {heldWeigh(0), es, "every row in the early-stopping hold-out has weight 0; the hold-out is drawn by Seed"},
		// training rows weigh 1, so only the hold-out could overflow
		"hold-out sum overflows": {heldWeigh(math.MaxFloat64 / 4), es, "sum past the float64 range"},
		// the hold-out weighs 1e308 in all: its sum is finite, its loss sum is not
		"hold-out loss overflows": {heldWeigh(1e308 / float64(len(held))), esr, "rescale the labels or the weights"},
	} {
		yc := y
		if c.p.Objective == Regression {
			yc = yr
		}
		if _, err := FitWith(X, yc, Options{Params: c.p, Weights: c.w}); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: error %v, want %q", name, err, c.want)
		}
	}
}

// holdoutRows replays fit's random early-stopping split of n rows and
// returns the rows it holds out.
func holdoutRows(n int, p Params) []int {
	q := p
	_ = q.fill()
	idx := iota0(n)
	sr := rand.New(rand.NewSource(q.Seed ^ 0x9e3779b9))
	nv := clamp(int(q.ValFraction*float64(n)), 1, n-1)
	sr.Shuffle(n, func(i, j int) { idx[i], idx[j] = idx[j], idx[i] })
	return idx[:nv]
}

// The two provenance fields are saved only for a weighted fit, survive a
// round trip, and enter the hash.
func TestWeightedProvenanceSaved(t *testing.T) {
	X, y := gridData(100, Binary, 9)
	w := make([]float64, len(X))
	for i := range w {
		w[i] = float64(i % 3)
	}
	for _, c := range []struct {
		w    []float64
		want bool
	}{{w, true}, {nil, false}} {
		m, err := FitWith(X, y, Options{Params: paramsFor(Binary), Weights: c.w})
		if err != nil {
			t.Fatal(err)
		}
		var buf bytes.Buffer
		if err := m.Save(&buf); err != nil {
			t.Fatal(err)
		}
		s := buf.String()
		if strings.Contains(s, `"weighted"`) != c.want || strings.Contains(s, `"zero_weight_rows"`) != c.want {
			t.Errorf("weighted %v: saved fields present %v", c.want, !c.want)
		}
		back, err := Load(&buf)
		if err != nil {
			t.Fatal(err)
		}
		if back.Provenance.Weighted != c.want || (c.want && back.Provenance.ZeroWeightRows != 34) {
			t.Errorf("round trip: weighted %v, zero rows %d", back.Provenance.Weighted, back.Provenance.ZeroWeightRows)
		}
		if c.want {
			h := mustSum(t, back)
			back.Provenance.ZeroWeightRows++
			h2 := mustSum(t, back)
			back.Provenance.Weighted = false
			if h3 := mustSum(t, back); h == h2 || h2 == h3 {
				t.Error("a provenance weight field is not in the hash")
			}
		}
	}
	// FitWith does not keep or change the caller's weights
	keep := slices.Clone(w)
	if _, err := FitWith(X, y, Options{Params: paramsFor(Binary), Weights: w}); err != nil || !slices.Equal(w, keep) {
		t.Errorf("FitWith changed the weights (err %v)", err)
	}
}
