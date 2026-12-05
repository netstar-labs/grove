package grove

import (
	"bytes"
	"math"
	"math/rand"
	"slices"
	"strings"
	"testing"
)

// phishRows draws synthetic phishing-like rows: domain age (days, heavy
// tailed), distinct IPs, certificate age (days, 10% missing) and a name
// entropy. Phish (class 1) is about 6.5% of rows: young domains with many IPs
// and fresh certificates, plus noise, so the classes overlap.
func phishRows(n int, seed int64) ([][]float64, []float64) {
	rng := rand.New(rand.NewSource(seed))
	X := make([][]float64, n)
	y := make([]float64, n)
	for i := range X {
		age := math.Exp(rng.NormFloat64()*1.5 + 6)
		ips := float64(rng.Intn(40))
		cert := math.Exp(rng.NormFloat64() + 4)
		ent := rng.Float64() * 5
		z := -5.2 - 0.9*math.Log(age/400) + 0.06*ips - 0.4*math.Log(cert/50) + 0.5*(ent-2.5) + rng.NormFloat64()
		if rng.Float64() < 1/(1+math.Exp(-z)) {
			y[i] = 1
		}
		if rng.Float64() < 0.1 {
			cert = math.NaN()
		}
		X[i] = []float64{age, ips, cert, ent}
	}
	return X, y
}

// handBinary is a one-tree Binary model on feature 0 with four leaves, so
// P(class 1) is sigmoid(-2), sigmoid(-0.5), sigmoid(0.5), sigmoid(2) for
// x0 = 1, 2, 3, 4.
func handBinary() *Model {
	return &Model{
		Version: modelVersion, Objective: Binary, NumClass: 1, NumFeature: 1, Base: []float64{0},
		Rounds: [][]tree{{{Nodes: []node{
			{Feature: 0, Threshold: 2, Left: 1, Right: 2},
			{Feature: 0, Threshold: 1, Left: 3, Right: 4},
			{Feature: 0, Threshold: 3, Left: 5, Right: 6},
			{Leaf: true, Value: -2}, {Leaf: true, Value: -0.5},
			{Leaf: true, Value: 0.5}, {Leaf: true, Value: 2},
		}}}},
	}
}

// TestConformalByHand works the thresholds out by hand. The nine calibration
// scores (1 - P(true class)), sorted, are .119 x4, .378 x2, .622 x2, .881.
func TestConformalByHand(t *testing.T) {
	m := handBinary()
	X := [][]float64{{1}, {1}, {1}, {2}, {2}, {3}, {3}, {4}, {4}}
	y := []float64{0, 0, 1, 0, 1, 1, 0, 1, 1}
	sets := func(t *testing.T) [][]int {
		var out [][]int
		for _, x := range []float64{1, 2, 3, 4} {
			s, err := m.PredictSet([]float64{x})
			if err != nil {
				t.Fatal(err)
			}
			out = append(out, s)
		}
		return out
	}
	for _, c := range []struct {
		alpha float64
		mode  string
		want  [][]int
	}{
		// rank ceil(10*0.8) = 8: .622, so a class is in when P >= .378
		{0.2, ConformalMarginal, [][]int{{0}, {0, 1}, {0, 1}, {1}}},
		// rank 6: .378, so P >= .622
		{0.4, ConformalMarginal, [][]int{{0}, {0}, {1}, {1}}},
		// rank ceil(3.5) = 4: .119, so P >= .881; the middle rows have no plausible class
		{0.65, ConformalMarginal, [][]int{{0}, nil, nil, {1}}},
		// rank ceil(9.5) = 10 > 9 rows: too few for 95%, so every class is in
		{0.05, ConformalMarginal, [][]int{{0, 1}, {0, 1}, {0, 1}, {0, 1}}},
		// by class: class 0 scores .119 .119 .378 .622, rank ceil(5*0.8) = 4: .622;
		// class 1 scores .119 .119 .378 .622 .881, rank ceil(4.8) = 5: .881
		{0.2, ConformalByClass, [][]int{{0, 1}, {0, 1}, {0, 1}, {1}}},
	} {
		cal, err := m.Calibrate(X, y, c.alpha, c.mode)
		if err != nil {
			t.Fatal(err)
		}
		m.Conformal = cal
		if got := sets(t); !slices.EqualFunc(got, c.want, slices.Equal[[]int]) {
			t.Errorf("alpha %g %s: sets %v, want %v", c.alpha, c.mode, got, c.want)
		}
	}
	m.Conformal, _ = m.Calibrate(X, y, 0.05, ConformalMarginal)
	if th := m.Conformal.Thresholds[0]; !th.All || th.N != 9 {
		t.Errorf("alpha 0.05 over 9 rows: %+v, want All", th)
	}
}

// conformalRank must match exact integer arithmetic, at every alpha in steps
// of 0.001: without the nudge, 6013 of these pairs would be one too high
// (the first at alpha 0.059, n 999).
func TestConformalRank(t *testing.T) {
	for n := 1; n <= 5000; n++ {
		for milli := 1; milli < 1000; milli++ {
			want := ((n+1)*(1000-milli) + 999) / 1000
			if got := conformalRank(n, float64(milli)/1000); got != want {
				t.Fatalf("rank(%d, %g) = %d, want %d", n, float64(milli)/1000, got, want)
			}
		}
	}
	// the fewest rows for a finite threshold: n*milli >= 1000-milli, in integers
	for _, milli := range []int{1, 5, 10, 20, 25, 50, 100, 150, 200, 250, 300, 500, 900} {
		want := (1000 - milli + milli - 1) / milli
		alpha := float64(milli) / 1000
		if got := ConformalMinRows(alpha); got != want {
			t.Errorf("ConformalMinRows(%g) = %d, want %d", alpha, got, want)
		}
		if threshold(make([]float64, want), alpha).All || !threshold(make([]float64, want-1), alpha).All {
			t.Errorf("alpha %g: %d rows should be the first with a finite threshold", alpha, want)
		}
	}
	if ConformalMinRows(0) != 0 || ConformalMinRows(1) != 0 {
		t.Error("ConformalMinRows outside (0,1) should be 0")
	}
}

// TestConformalGuarantee checks the promise itself. Each trial draws fresh
// calibration and test rows from the same distribution, calibrates and
// measures coverage. Split conformal guarantees mean coverage of at least
// 1-alpha, and at most 1-alpha+1/(n+1) when scores do not tie; tree scores
// do tie, so only a loose upper bound is checked. By class, the guarantee
// holds for the rare class too; marginal calibration does not promise that,
// and on this data it misses it, which is why "class" exists.
func TestConformalGuarantee(t *testing.T) {
	X, y := phishRows(4000, 1)
	m, err := Fit(X, y, Params{Objective: Binary, Rounds: 40, MaxDepth: 4})
	if err != nil {
		t.Fatal(err)
	}
	const trials, nCal, nTest, alpha = 200, 500, 500, 0.1
	type acc struct{ cov, rows [2]float64 }
	var marg, byClass acc
	var covM, covC float64
	for trial := 0; trial < trials; trial++ {
		cX, cy := phishRows(nCal, int64(100+trial))
		tX, ty := phishRows(nTest, int64(100000+trial))
		for _, mode := range []string{ConformalMarginal, ConformalByClass} {
			cal, err := m.Calibrate(cX, cy, alpha, mode)
			if err != nil {
				t.Fatal(err)
			}
			m.Conformal = cal
			r, err := m.Coverage(tX, ty)
			if err != nil {
				t.Fatal(err)
			}
			a, cov := &marg, &covM
			if mode == ConformalByClass {
				a, cov = &byClass, &covC
			}
			*cov += float64(r.Covered) / float64(r.Rows)
			for _, pc := range r.PerClass {
				a.cov[pc.Class] += float64(pc.Covered)
				a.rows[pc.Class] += float64(pc.Rows)
			}
		}
	}
	covM /= trials
	covC /= trials
	// sampling error of the mean over trials is about 0.001; allow 0.005
	if covM < 1-alpha-0.005 || covM > 1-alpha+0.04 {
		t.Errorf("marginal: mean coverage %.4f, want about %.2f or a little more", covM, 1-alpha)
	}
	if covC < 1-alpha-0.005 {
		t.Errorf("by class: mean coverage %.4f, want at least %.2f", covC, 1-alpha)
	}
	for k := 0; k < 2; k++ {
		if c := byClass.cov[k] / byClass.rows[k]; c < 1-alpha-0.01 {
			t.Errorf("by class: class %d coverage %.4f, want at least %.2f", k, c, 1-alpha)
		}
	}
	if marg.rows[1] < 1000 {
		t.Fatalf("fixture: only %v phish test rows", marg.rows[1])
	}
	// the reason class mode is the default, as docs/why.md shows: marginal
	// keeps its average promise and leaves the rare class out
	if c := marg.cov[1] / marg.rows[1]; c > 0.5 {
		t.Errorf("marginal covers phish %.4f; this fixture should show it missing the rare class", c)
	}
}

func TestConformalRegression(t *testing.T) {
	gen := func(n int, seed int64) ([][]float64, []float64) {
		rng := rand.New(rand.NewSource(seed))
		X, y := make([][]float64, n), make([]float64, n)
		for i := range X {
			X[i] = []float64{rng.Float64(), rng.Float64()}
			y[i] = 10*X[i][0] + 3*X[i][1] + rng.NormFloat64()
		}
		return X, y
	}
	X, y := gen(3000, 1)
	m, err := Fit(X, y, Params{Objective: Regression, Rounds: 60, MaxDepth: 4})
	if err != nil {
		t.Fatal(err)
	}
	const trials, alpha = 150, 0.1
	var cov float64
	for trial := 0; trial < trials; trial++ {
		cX, cy := gen(300, int64(10+trial))
		tX, ty := gen(400, int64(9000+trial))
		if m.Conformal, err = m.Calibrate(cX, cy, alpha, "ignored for regression"); err != nil {
			t.Fatal(err)
		}
		// the interval is the prediction plus or minus the rank-th absolute residual
		res := make([]float64, len(cX))
		for i, x := range cX {
			res[i] = math.Abs(cy[i] - m.PredictValue(x))
		}
		slices.Sort(res)
		q := res[conformalRank(len(res), alpha)-1]
		lo, hi, _ := m.PredictInterval(tX[0])
		if v := m.PredictValue(tX[0]); lo != v-q || hi != v+q {
			t.Fatalf("interval [%g, %g], want %g +- %g", lo, hi, v, q)
		}
		r, err := m.Coverage(tX, ty)
		if err != nil {
			t.Fatal(err)
		}
		if math.Abs(r.MeanSize-2*q) > 1e-9 {
			t.Fatalf("mean width %g, want %g", r.MeanSize, 2*q)
		}
		cov += float64(r.Covered) / float64(r.Rows)
	}
	// continuous residuals rarely tie, so both bounds apply: [0.9, 0.9+1/301]
	if cov /= trials; cov < 1-alpha-0.005 || cov > 1-alpha+1.0/301+0.005 {
		t.Errorf("regression: mean coverage %.4f, want in [%.3f, %.4f]", cov, 1-alpha, 1-alpha+1.0/301)
	}
	if m.Conformal.Mode != ConformalMarginal {
		t.Errorf("regression mode %q, want marginal", m.Conformal.Mode)
	}
	// 5 rows at alpha 0.1: rank ceil(6*0.9) = 6 > 5, so the interval is unbounded
	if m.Conformal, err = m.Calibrate(X[:5], y[:5], alpha, ""); err != nil {
		t.Fatal(err)
	}
	if !m.Conformal.Thresholds[0].All {
		t.Fatal("5 rows at alpha 0.1: want All")
	}
	if lo, hi, _ := m.PredictInterval(X[0]); !math.IsInf(lo, -1) || !math.IsInf(hi, 1) {
		t.Errorf("too few rows: interval [%g, %g], want unbounded", lo, hi)
	}
	if r, _ := m.Coverage(X[:50], y[:50]); r.Covered != 50 || !math.IsInf(r.MeanSize, 1) {
		t.Errorf("unbounded coverage %d/50 width %g, want 50 and +Inf", r.Covered, r.MeanSize)
	}
	// the interval is closed: a label exactly on either end is covered. One
	// calibration row at alpha 0.5 (rank ceil(2*0.5) = 1) makes Q its residual:
	// x 4 predicts 2, y 3, so Q = 1 and the interval at x 4 is exactly [1, 3].
	e := handBinary()
	e.Objective = Regression
	if e.Conformal, err = e.Calibrate([][]float64{{4}}, []float64{3}, 0.5, ""); err != nil {
		t.Fatal(err)
	}
	if lo, hi, _ := e.PredictInterval([]float64{4}); lo != 1 || hi != 3 {
		t.Fatalf("interval [%g, %g], want [1, 3]", lo, hi)
	}
	if r, _ := e.Coverage([][]float64{{4}, {4}}, []float64{1, 3}); r.Covered != 2 {
		t.Errorf("labels on the ends: %d of 2 covered, want 2", r.Covered)
	}
	// a residual that overflows would make a threshold the file cannot hold
	h := handBinary()
	h.Objective, h.Base = Regression, []float64{1e308}
	if _, err := h.Calibrate([][]float64{{4}}, []float64{-1e308}, 0.5, ""); err == nil || !strings.Contains(err.Error(), "overflows") {
		t.Errorf("overflowing residual: err %v, want overflows", err)
	}
}

// Coverage's counts, recounted by hand from the sets.
func TestCoverageCounts(t *testing.T) {
	X, y := phishRows(3000, 2)
	m, _ := Fit(X, y, Params{Objective: Binary, Rounds: 30, MaxDepth: 4})
	cX, cy := phishRows(800, 3)
	m.Conformal, _ = m.Calibrate(cX, cy, 0.05, ConformalByClass)
	tX, ty := phishRows(1500, 4)
	r, err := m.Coverage(tX, ty)
	if err != nil {
		t.Fatal(err)
	}
	var want CoverageReport
	want.Rows = len(tX)
	want.PerClass = []ClassCoverage{{Class: 0}, {Class: 1}}
	size := 0
	for i, x := range tX {
		p := m.Predict(x)[0]
		var set []int
		for k, pk := range []float64{1 - p, p} {
			th := m.Conformal.Thresholds[k]
			if th.All || 1-pk <= th.Q {
				set = append(set, k)
			}
		}
		c := int(ty[i])
		want.PerClass[c].Rows++
		if slices.Contains(set, c) {
			want.Covered++
			want.PerClass[c].Covered++
		}
		switch len(set) {
		case 0:
			want.Empty++
		case 1:
			want.Single++
			want.PerClass[set[0]].Alone++
			if set[0] == c {
				want.SingleCorrect++
				want.PerClass[c].Right++
			}
		default:
			want.Multi++
		}
		size += len(set)
	}
	want.MeanSize = float64(size) / float64(len(tX))
	if r.Rows != want.Rows || r.Covered != want.Covered || r.Empty != want.Empty || r.Single != want.Single ||
		r.Multi != want.Multi || r.SingleCorrect != want.SingleCorrect || r.MeanSize != want.MeanSize ||
		!slices.Equal(r.PerClass, want.PerClass) {
		t.Errorf("coverage %+v, recount %+v", r, want)
	}
	if a := want.PerClass; a[0].Alone == a[0].Right || a[1].Alone == 0 || a[1].Right == 0 {
		t.Errorf("fixture: want wrong {0} singletons and some right {1} singletons, got %+v", a)
	}
	if want.Single == 0 || want.Multi == 0 {
		t.Errorf("fixture: want both singletons and multi-class sets, got %+v", want)
	}
}

// A multiclass calibration by class has one threshold per class.
func TestConformalMulticlass(t *testing.T) {
	X, y := gen3(3000, 1)
	m, err := Fit(X, y, Params{Objective: Multiclass, NumClass: 3, Rounds: 30, MaxDepth: 3})
	if err != nil {
		t.Fatal(err)
	}
	cX, cy := gen3(900, 2)
	m.Conformal, err = m.Calibrate(cX, cy, 0.1, ConformalByClass)
	if err != nil || len(m.Conformal.Thresholds) != 3 {
		t.Fatalf("calibrate: %v %+v", err, m.Conformal)
	}
	tX, ty := gen3(1500, 3)
	r, _ := m.Coverage(tX, ty)
	for _, pc := range r.PerClass {
		if c := float64(pc.Covered) / float64(pc.Rows); c < 0.85 {
			t.Errorf("class %d coverage %.3f on one draw, want about 0.9", pc.Class, c)
		}
	}
}

func TestConformalSaveLoadAndErrors(t *testing.T) {
	X, y := phishRows(2000, 5)
	m, _ := Fit(X, y, Params{Objective: Binary, Rounds: 10, MaxDepth: 3})
	if _, err := m.PredictSet(X[0]); err != ErrNoConformal {
		t.Errorf("uncalibrated PredictSet: %v", err)
	}
	if _, err := m.Coverage(X, y); err != ErrNoConformal {
		t.Errorf("uncalibrated Coverage: %v", err)
	}
	cX, cy := phishRows(500, 6)
	for _, c := range []struct {
		alpha float64
		mode  string
		X     [][]float64
		y     []float64
		want  string
	}{
		{0, ConformalByClass, cX, cy, "alpha"},
		{1, ConformalByClass, cX, cy, "alpha"},
		{math.NaN(), ConformalByClass, cX, cy, "alpha"},
		{0.1, "nope", cX, cy, "unknown conformal mode"},
		{0.1, ConformalByClass, nil, nil, "non-empty"},
		{0.1, ConformalByClass, cX, cy[:10], "non-empty"},
		{0.1, ConformalByClass, [][]float64{{1, 2}}, []float64{0}, "features"},
		{0.1, ConformalByClass, cX[:2], []float64{0, 2}, "not a class index"},
		{0.1, ConformalByClass, cX[:2], []float64{0, 0.5}, "not a class index"},
	} {
		if _, err := m.Calibrate(c.X, c.y, c.alpha, c.mode); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("Calibrate(alpha %g, %q): %v, want %q", c.alpha, c.mode, err, c.want)
		}
	}
	m.Conformal, _ = m.Calibrate(cX, cy, 0.1, ConformalByClass)
	if _, _, err := m.PredictInterval(X[0]); err == nil {
		t.Error("PredictInterval on a classifier should fail")
	}
	if _, err := m.PredictSet([]float64{1}); err == nil {
		t.Error("PredictSet on a short row should fail")
	}

	var buf bytes.Buffer
	if err := m.Save(&buf); err != nil {
		t.Fatal(err)
	}
	saved := buf.String()
	m2, err := Load(strings.NewReader(saved))
	if err != nil {
		t.Fatal(err)
	}
	if m2.Conformal == nil || m2.Conformal.Alpha != 0.1 || !slices.Equal(m2.Conformal.Thresholds, m.Conformal.Thresholds) || m2.Conformal.DataHash != DataHash(cX, cy) {
		t.Fatalf("round trip: %+v, want %+v", m2.Conformal, m.Conformal)
	}
	for i, x := range X[:200] {
		a, _ := m.PredictSet(x)
		b, _ := m2.PredictSet(x)
		if !slices.Equal(a, b) {
			t.Fatalf("row %d: set %v before save, %v after", i, a, b)
		}
	}
	// the calibration is covered by the hash
	tampered := strings.Replace(saved, `"alpha": 0.1`, `"alpha": 0.2`, 1)
	if tampered == saved {
		t.Fatal("fixture: alpha not found")
	}
	if _, err := Load(strings.NewReader(tampered)); err == nil || !strings.Contains(err.Error(), "hash mismatch") {
		t.Errorf("tampered calibration: %v", err)
	}
	// a malformed calibration is refused even without a hash
	for _, bad := range []*Conformal{
		{Alpha: 0.1, Mode: ConformalByClass, Thresholds: []ConformalThreshold{{N: 1}}},
		{Alpha: 0.1, Mode: "nope", Thresholds: []ConformalThreshold{{N: 1}}},
		{Alpha: 1.5, Mode: ConformalMarginal, Thresholds: []ConformalThreshold{{N: 1}}},
		{Alpha: 0.1, Mode: ConformalMarginal, Thresholds: []ConformalThreshold{{N: 1, Q: -3}}},
		{Alpha: 0.1, Mode: ConformalMarginal, Thresholds: []ConformalThreshold{{N: 1, Q: 1.5}}},
		{Alpha: 0.1, Mode: ConformalMarginal, Thresholds: []ConformalThreshold{{N: -5, Q: 0.5}}},
		{Alpha: 0.1, Mode: ConformalMarginal, Thresholds: []ConformalThreshold{{N: 1, Q: math.NaN()}}},
		{Alpha: 0.1, Mode: ConformalMarginal, Thresholds: []ConformalThreshold{{N: 1, Q: 0.5}}, Rows: -1},
	} {
		c := *m
		c.Conformal, c.Hash = bad, ""
		if err := c.validate(); err == nil {
			t.Errorf("validate accepted %+v", bad)
		}
	}
	// the edges are fine: q 0 and 1 for a classifier, any residual for Regression
	for _, q := range []float64{0, 1} {
		c := *m
		c.Conformal = &Conformal{Alpha: 0.1, Mode: ConformalMarginal, Thresholds: []ConformalThreshold{{N: 1, Q: q}}}
		if err := c.validate(); err != nil {
			t.Errorf("q %g refused: %v", q, err)
		}
	}
	r := handBinary()
	r.Objective = Regression
	r.Conformal = &Conformal{Alpha: 0.1, Mode: ConformalMarginal, Thresholds: []ConformalThreshold{{N: 1, Q: 1e300}}}
	if err := r.validate(); err != nil {
		t.Errorf("regression half-width 1e300 refused: %v", err)
	}
	// a one-class "multiclass" file would be scored as Binary, and PredictSet
	// would index a second threshold it does not have: Load refuses it
	hostile := `{"version":1,"objective":"multiclass","num_class":1,"num_feature":1,"base":[0],"learning_rate":0.1,"rounds":[],` +
		`"conformal":{"alpha":0.1,"mode":"class","thresholds":[{"n":50,"q":0.5}],"rows":50,"data_hash":"x"}}`
	if _, err := Load(strings.NewReader(hostile)); err == nil || !strings.Contains(err.Error(), "num_class 1") {
		t.Errorf("one-class multiclass model: err %v", err)
	}
	for _, bad := range []string{`"objective":"binary","num_class":2,"num_feature":1,"base":[0,0]`, `"objective":"regression","num_class":2,"num_feature":1,"base":[0,0]`} {
		if _, err := Load(strings.NewReader(`{"version":1,` + bad + `,"learning_rate":0.1,"rounds":[]}`)); err == nil {
			t.Errorf("accepted %s", bad)
		}
	}
}

// Labels are checked as floats before any conversion to int: converting NaN,
// an infinity or a value past int's range is platform-dependent (amd64 gives
// the most negative int, which passed the old check and then indexed with it).
func TestClassIndex(t *testing.T) {
	for _, tc := range []struct {
		y    float64
		want bool
	}{
		{0, true}, {math.Copysign(0, -1), true}, {2, true}, {3, false}, {-1, false}, {1.5, false}, {-0.5, false},
		{math.NaN(), false}, {math.Inf(1), false}, {math.Inf(-1), false}, {1e300, false}, {9.3e18, false}, {1e19, false},
	} {
		if got := classIndex(tc.y, 3); got != tc.want {
			t.Errorf("classIndex(%g, 3) = %v, want %v", tc.y, got, tc.want)
		}
	}
	X := [][]float64{{1}, {2}, {3}, {4}}
	m := handBinary()
	for _, bad := range []float64{math.NaN(), math.Inf(1), 1e300, 9.3e18, 1.5} {
		y := []float64{0, 1, 1, bad}
		if _, err := Fit(X, y, Params{Objective: Multiclass, NumClass: 3, Rounds: 2}); err == nil {
			t.Errorf("Fit accepted multiclass label %g", bad)
		}
		if _, err := m.Calibrate(X, y, 0.1, ConformalByClass); err == nil {
			t.Errorf("Calibrate accepted label %g", bad)
		}
		m.Conformal = &Conformal{Alpha: 0.1, Mode: ConformalMarginal, Thresholds: []ConformalThreshold{{N: 9, Q: 0.5}}}
		if _, err := m.Coverage(X, y); err == nil {
			t.Errorf("Coverage accepted label %g", bad)
		}
		m.Conformal = nil
	}
}
